import time
import json
import numpy as np
from pathlib import Path
from logging import INFO
from typing import Callable, Optional, Dict, List, Tuple, Any
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
from flwr.common import log
from flwr.serverapp import Grid
from flwr.serverapp.strategy import FedAvg, Result
import math


class SyncFedAvg(FedAvg):
    def _log_strategy_start_info(
        self,
        num_rounds: int,
        initial_arrays: ArrayRecord,
        train_config: ConfigRecord,
        evaluate_config: ConfigRecord,
    ) -> None:
        log(INFO, f"          ├── 总轮数: {num_rounds}")
        log(INFO, f"          ├── 模型参数: ArrayRecord")
        log(INFO, f"          ├── 训练配置: {dict(train_config)}")
        log(INFO, f"          ├── 评估配置: {dict(evaluate_config) if evaluate_config else '空'}")
        log(INFO, "          ├── 采样策略:")
        log(INFO, f"          │       ├── 参与比例: 训练({self.fraction_fit}) | 评估(0.5)")
        log(INFO, f"          │       ├── 最小节点数: 训练({self.min_fit_clients}) | 评估(2)")
        log(INFO, "          └── 记录键值:")
        log(INFO, "                  ├── 权重依据: 'num-examples'")
        log(INFO, "                  ├── 模型键: 'arrays'")
        log(INFO, "                  └── 配置键: 'config'")

    def __init__(self, 
                 num_supernodes: int = 30, 
                 lr: float = 0.05,
                 lr_decay: float = 0.95,
                 fraction_fit: float = 0.2,
                 min_fit_clients: int = 1,
                 cost_calibrate_xi: float = 1.0,  # 成本校准系数ξ（与OCSPA一致）
                 cost_weight_alpha: float = 0.1,   # 新增：成本权重α（从配置文件读取）
                 price_multiplier: float = 1.2,    # 新增：定价乘数（成本×1.2）
                 *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_supernodes = num_supernodes
        self.learning_rate = lr
        self.lr_decay = lr_decay
        self.save_path = None
        self.run_dir = None

        self.fraction_fit = fraction_fit
        self.min_fit_clients = min_fit_clients

        # 统计变量
        self.round_latency_stats = {}
        self.client_latency_log = []
        self.current_round = 0
        self.global_version = 0
        self.current_arrays = None
        self.round_client_latencies = {}  # 存储每轮客户端时延明细
        
        # 客户端异构参数（与OCSPA一致）
        self.client_hetero_params = {}
        
        # 定价相关变量（修改）
        self.xi = cost_calibrate_xi  # 成本校准系数（与OCSPA共用）
        self.price_multiplier = price_multiplier  # 定价乘数（成本×1.2）
        self.round_client_cost = {}  # {轮次: {client_id: 成本cₙᵗ}}
        self.round_client_price = {}  # {轮次: {client_id: 定价值pₙᵗ}}
        self.round_total_price = {}  # {轮次: 总定价（选中客户端定价之和）}
        self.selected_clients_per_round = {}  # {轮次: 选中客户端ID列表}
        self.selected_clients_cost_per_round = {}  # {轮次: {client_id: 选中客户端成本}}
        self.selected_clients_price_per_round = {}  # 新增：选中客户端定价明细

        # ========== 新增：服务器代价相关变量 ==========
        self.cost_weight_alpha = cost_weight_alpha  # 成本权重α
        self.round_server_cost_fedavg = {}  # {轮次: 每轮服务器代价}
        self.total_server_cost_fedavg = 0.0  # 累计所有轮次服务器总代价

        log(INFO, f"初始化同步FedAvg策略: 客户端总数={num_supernodes}, 初始学习率={lr}, ξ={cost_calibrate_xi}, α={cost_weight_alpha}, 定价乘数={price_multiplier}")

    def set_save_path_and_run_dir(self, path, run_dir):
        self.save_path = path
        self.run_dir = run_dir

    def _init_client_hetero_params(self, client_id: str, config: ConfigRecord):
        """初始化客户端异构参数（与OCSPA完全一致）"""
        if client_id in self.client_hetero_params:
            return
        
        # 固定种子确保参数一致
        try:
            seed = int(client_id) % (2**32 - 1)
        except ValueError:
            seed = hash(client_id) % (2**32 - 1)
        np.random.seed(seed)

        # 生成算力（对数正态分布）
        log_mean = config.get("compute_lognorm_mean", 5.0)
        log_sigma = config.get("compute_lognorm_sigma", 0.8)
        min_flops = config.get("min_flops", 10)
        max_flops = config.get("max_flops", 500)
        flops = np.exp(np.random.normal(loc=log_mean, scale=log_sigma))
        flops = np.clip(flops, min_flops, max_flops)

        # 生成上行带宽和SNR
        uplink_bw_min = config.get("uplink_bandwidth_min", 100000)
        uplink_bw_max = config.get("uplink_bandwidth_max", 5000000)
        uplink_bw = np.random.uniform(uplink_bw_min, uplink_bw_max)
        
        uplink_snr_min = config.get("uplink_snr_min", 0)
        uplink_snr_max = config.get("uplink_snr_max", 20)
        uplink_snr = np.random.uniform(uplink_snr_min, uplink_snr_max)

        self.client_hetero_params[client_id] = {
            "flops": flops,
            "uplink_bw": uplink_bw,
            "uplink_snr": uplink_snr,
            "data_size": np.random.randint(500, 2000)
        }

    def _calculate_communication_latency(self, model_size: int, downlink_bw: int, uplink_bw: float, 
                                         downlink_snr: float, uplink_snr: float) -> float:
        """计算通信时延（与OCSPA完全一致）"""
        snr_d_linear = 10 ** (downlink_snr / 10)
        snr_u_linear = 10 ** (uplink_snr / 10)
        
        downlink_capacity = downlink_bw * math.log2(1 + snr_d_linear)
        download_latency = model_size * 8 / downlink_capacity
        
        upload_data_size = model_size / 10
        uplink_capacity = uplink_bw * math.log2(1 + snr_u_linear)
        upload_latency = upload_data_size * 8 / uplink_capacity
        
        return download_latency + upload_latency

    def _calculate_compute_latency(self, fpo_per_batch: int, client_flops: float, data_size: int, 
                                  batch_size: int, local_epochs: int, jitter_factor: float = 0.5) -> float:
        """计算计算时延（与OCSPA完全一致）"""
        num_batches_per_epoch = math.ceil(data_size / batch_size)
        total_batches = num_batches_per_epoch * local_epochs
        
        client_flops_per_sec = client_flops * 1e9
        min_batch_time = fpo_per_batch / client_flops_per_sec
        
        np.random.seed(int(client_flops) % (2**32 - 1))
        exponential_samples = np.random.exponential(scale=1/jitter_factor, size=total_batches)
        batch_jitter = min_batch_time * exponential_samples
        
        batch_times = min_batch_time + batch_jitter
        total_compute_latency = np.sum(batch_times)
        
        return total_compute_latency

    def _compute_client_latency(self, client_id: str, config: ConfigRecord) -> Dict[str, float]:
        """计算客户端总时延（与OCSPA完全一致）"""
        hetero_params = self.client_hetero_params[client_id]
        
        model_size = config.get("model_param_size", 248000)
        downlink_bw = config.get("downlink_bandwidth", 4800000)
        downlink_snr = config.get("downlink_snr", 10)
        fpo_per_batch = config.get("fpo_per_minibatch", 65000000)
        batch_size = config.get("batch-size", 128)
        local_epochs = config.get("local-epochs", 2)
        jitter_factor = config.get("compute_jitter_factor", 0.5)
        
        comm_latency = self._calculate_communication_latency(
            model_size, downlink_bw, hetero_params["uplink_bw"],
            downlink_snr, hetero_params["uplink_snr"]
        )
        
        compute_latency = self._calculate_compute_latency(
            fpo_per_batch, hetero_params["flops"], hetero_params["data_size"],
            batch_size, local_epochs, jitter_factor
        )
        
        total_latency = comm_latency + compute_latency
        
        return {
            "comm": comm_latency,
            "compute": compute_latency,
            "total": total_latency
        }

    def _compute_client_cost(self, client_id: str, config: ConfigRecord) -> float:
        """计算客户端成本（与OCSPA一致：cₙᵗ = ξ / Tₙᵗ）"""
        latency = self._compute_client_latency(client_id, config)
        total_latency = latency["total"] if latency["total"] > 0 else 1e-6  # 避免除0
        cost_val = self.xi / total_latency
        return cost_val

    def configure_train(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> tuple[list[Message], list[str]]:
        """配置训练任务（修改定价逻辑）"""
        self.current_round = server_round
        
        # 初始化轮次统计
        self.round_latency_stats[server_round] = {
            "max_client_latency": 0.0,
            "compute_aggregate_latency": 0.0,
            "client_count": 0
        }
        
        # 获取所有客户端ID
        try:
            all_client_ids = [str(node_id) for node_id in grid.get_node_ids()]
        except Exception as e:
            log(INFO, f"【configure_train】获取客户端失败: {e}，使用默认ID")
            all_client_ids = [str(i) for i in range(self.num_supernodes)]
        
        if not all_client_ids:
            log(INFO, f"【configure_train】轮次{server_round}无可用客户端")
            return [], []
        
        # 初始化客户端异构参数
        for cid in all_client_ids:
            self._init_client_hetero_params(cid, config)
        
        # 原始随机选择逻辑
        num_selected = max(
            self.min_fit_clients,
            int(len(all_client_ids) * self.fraction_fit)
        )
        selected_ids = np.random.choice(all_client_ids, size=num_selected, replace=False).tolist()
        self.selected_clients_per_round[server_round] = selected_ids
        
        # ========== 修改：定价核心逻辑（取消统一定价，改为成本×1.2） ==========
        # 1. 计算本轮所有客户端的成本
        current_round_cost = {}
        for cid in all_client_ids:
            current_round_cost[cid] = self._compute_client_cost(cid, config)
        self.round_client_cost[server_round] = current_round_cost.copy()
        
        # 2. 计算每个客户端的定价（选中=成本×1.2，未选中=0）
        current_round_price = {}
        selected_client_price = {}  # 选中客户端定价明细
        for cid in all_client_ids:
            if cid in selected_ids:
                # 核心修改：定价=自身成本×1.2
                price_val = current_round_cost[cid] * self.price_multiplier
                current_round_price[cid] = price_val
                selected_client_price[cid] = price_val
            else:
                current_round_price[cid] = 0.0  # 未选中客户端定价为0
        self.round_client_price[server_round] = current_round_price.copy()
        self.selected_clients_price_per_round[server_round] = selected_client_price.copy()
        
        # 3. 计算本轮总定价（选中客户端定价之和）
        current_total_price = sum(selected_client_price.values())
        self.round_total_price[server_round] = current_total_price
        
        # 日志输出（修改后）
        log(INFO, f"【FedAvg定价】轮次{server_round}：选中客户端{selected_ids}")
        log(INFO, f"【FedAvg定价】选中客户端成本: { {cid: round(v,4) for cid,v in current_round_cost.items() if cid in selected_ids} }")
        log(INFO, f"【FedAvg定价】选中客户端定价(×{self.price_multiplier}): { {cid: round(v,4) for cid,v in selected_client_price.items()} }")
        log(INFO, f"【FedAvg定价】本轮总定价: {current_total_price:.4f}")
        
        # 重置本轮客户端时延存储
        self.round_client_latencies = {}
        
        # 构造任务消息
        task_messages = []
        for client_id_str in selected_ids:
            client_id = int(client_id_str)
            
            # 计算客户端时延并存储
            latency = self._compute_client_latency(client_id_str, config)
            self.round_client_latencies[client_id_str] = latency
            
            # 更新最大时延
            if latency["total"] > self.round_latency_stats[server_round]["max_client_latency"]:
                self.round_latency_stats[server_round]["max_client_latency"] = latency["total"]
            
            # 构造任务配置
            task_config = ConfigRecord(config.copy())
            task_config["global_version"] = self.global_version
            task_config["client_id"] = client_id_str
            task_config["task_id"] = f"sync_fedavg_{server_round}_{client_id_str}"
            
            # 构造Message对象
            msg = Message(
                content=RecordDict({
                    "arrays": arrays,
                    "config": task_config
                }),
                dst_node_id=client_id,
                message_type="train"
            )
            
            task_messages.append(msg)
        
        return task_messages, selected_ids

    def _process_replies(self, replies: List[Message]) -> List[Dict]:
        """处理客户端回复（保持原有逻辑）"""
        updates = []
        
        for reply in replies:
            if not (reply.has_content() and all(k in reply.content for k in ["arrays", "metrics", "config"])):
                log(INFO, "【回复处理】回复缺少必要字段，跳过")
                continue
            
            content = reply.content
            client_id = content["config"].get("client_id")
            task_id = content["config"].get("task_id")
            client_version = content["config"].get("global_version", 0)
            
            # 记录时延信息
            metrics = content["metrics"]
            client_total_latency = metrics.get("client_total_latency", 0.0)
            
            # 更新轮次最大时延
            if self.current_round in self.round_latency_stats and client_id in self.round_client_latencies:
                formula_latency = self.round_client_latencies[client_id]["total"]
                if formula_latency > self.round_latency_stats[self.current_round]["max_client_latency"]:
                    self.round_latency_stats[self.current_round]["max_client_latency"] = formula_latency
            
            # 记录客户端时延明细（含成本/定价）
            self.client_latency_log.append({
                "task_id": task_id,
                "client_id": client_id,
                "round": self.current_round,
                "comm_latency": self.round_client_latencies.get(client_id, {}).get("comm", 0.0),
                "compute_latency": self.round_client_latencies.get(client_id, {}).get("compute", 0.0),
                "total_latency": self.round_client_latencies.get(client_id, {}).get("total", 0.0),
                "train_loss": float(metrics.get("train_loss", 0.0)),
                "client_cost": self.round_client_cost.get(self.current_round, {}).get(client_id, 0.0),
                "client_price": self.round_client_price.get(self.current_round, {}).get(client_id, 0.0)
            })
            
            # 收集更新
            updates.append({
                "arrays": content["arrays"],
                "metrics": metrics,
                "config": content["config"],
                "client_id": client_id,
                "num_examples": metrics.get("num-examples", 1)
            })
        
        return updates

    def _weighted_average(self, params_list: List[Dict], weights: List[float]) -> Dict:
        """加权平均聚合（保持原有逻辑）"""
        aggregated = {}
        for key in params_list[0].keys():
            aggregated[key] = sum(weights[i] * params_list[i][key] for i in range(len(params_list)))
        return aggregated

    def _aggregate_updates(self, updates: List[Dict]) -> Tuple[Optional[ArrayRecord], Optional[MetricRecord]]:
        """聚合客户端更新（保持服务器代价计算逻辑不变）"""
        if not updates:
            log(INFO, "【聚合】无客户端更新，跳过")
            return None, None
        
        log(INFO, f"【聚合】开始聚合{len(updates)}个客户端更新")
        
        # 计算权重（基于数据量）
        total_examples = sum(u["num_examples"] for u in updates)
        weights = [u["num_examples"] / total_examples for u in updates]
        
        # 提取参数
        params_list = [u["arrays"].to_torch_state_dict() for u in updates]
        
        # 加权平均聚合
        try:
            aggregated_delta = self._weighted_average(params_list, weights)
            
            # 更新全局模型
            old_global_params = self.current_arrays.to_torch_state_dict()
            new_global_params = {
                key: old_global_params[key] + self.learning_rate * aggregated_delta[key]
                for key in old_global_params.keys()
            }
            
            aggregated_arrays = ArrayRecord(new_global_params)
            self.global_version += 1
            self.current_arrays = aggregated_arrays
            
            # 学习率衰减
            self.learning_rate *= self.lr_decay
            
            # 聚合指标
            avg_loss = sum(weights[i] * updates[i]["metrics"].get("train_loss", 0.0) 
                          for i in range(len(updates)))
            
            agg_metrics = MetricRecord({
                "train_loss": avg_loss,
                "num_examples": total_examples,
                "client_count": len(updates)
            })
            
            # 记录公式化聚合时延（最大客户端时延）
            if self.current_round in self.round_latency_stats:
                self.round_latency_stats[self.current_round]["compute_aggregate_latency"] = self.round_latency_stats[self.current_round]["max_client_latency"]
                self.round_latency_stats[self.current_round]["client_count"] = len(updates)
            
            # ========== 服务器代价计算逻辑（保持不变） ==========
            if self.current_round in self.round_latency_stats and self.current_round in self.round_total_price:
                # 获取聚合时延和总定价
                aggregate_latency = self.round_latency_stats[self.current_round]["compute_aggregate_latency"]
                total_price = self.round_total_price[self.current_round]
                
                # 计算服务器代价：聚合时延 × (1 - α) + 支付成本 × α
                server_cost = (aggregate_latency * (1 - self.cost_weight_alpha)) + (total_price * self.cost_weight_alpha)
                
                # 存储每轮代价并累加总代价
                self.round_server_cost_fedavg[self.current_round] = server_cost
                self.total_server_cost_fedavg += server_cost
                
                # 日志输出服务器代价明细
                log(INFO, f"【FedAvg服务器代价】轮次{self.current_round}：聚合时延={aggregate_latency:.4f}s，总定价={total_price:.4f}，α={self.cost_weight_alpha}，服务器代价={server_cost:.4f}")
            
            log(INFO, f"【聚合】完成，全局版本v{self.global_version}，平均损失={avg_loss:.4f}")
            return aggregated_arrays, agg_metrics
            
        except Exception as e:
            log(INFO, f"【聚合】失败: {str(e)}")
            return None, None

    def start(
        self,
        grid: Grid,
        initial_arrays: ArrayRecord,
        num_rounds: int = 3,
        timeout: float = 3600,
        train_config: Optional[ConfigRecord] = None,
        evaluate_config: Optional[ConfigRecord] = None,
        evaluate_fn: Optional[Callable[[int, ArrayRecord], Optional[MetricRecord]]] = None,
    ) -> Result:
        """启动同步FedAvg训练（补充定价明细日志保存）"""
        log(INFO, "\n===== 启动同步FedAvg策略（带独立定价和服务器代价） =====")
        self._log_strategy_start_info(num_rounds, initial_arrays, train_config, evaluate_config)
        
        train_config = ConfigRecord() if not train_config else train_config
        evaluate_config = ConfigRecord() if not evaluate_config else evaluate_config
        result = Result()
        self.current_arrays = initial_arrays
        
        # 初始评估
        if evaluate_fn:
            initial_eval = evaluate_fn(0, initial_arrays)
            if initial_eval:
                log(INFO, f"【start】初始评估结果：准确率={initial_eval.get('accuracy', 0):.4f}, 损失={initial_eval.get('loss', 0):.4f}")
                result.evaluate_metrics_serverapp[0] = initial_eval

        # 主训练循环
        for current_round in range(1, num_rounds + 1):
            log(INFO, f"\n===== 【start】开始第{current_round}/{num_rounds}轮 =====")
            
            # 配置训练任务
            task_messages, selected_ids = self.configure_train(
                current_round, self.current_arrays, train_config, grid
            )
            
            if not task_messages:
                log(INFO, f"【start】轮次{current_round}无训练任务，跳过")
                continue
            
            # 发送任务并等待回复
            log(INFO, f"【start】发送{len(task_messages)}个训练任务")
            replies = grid.send_and_receive(messages=task_messages, timeout=60)
            
            if not replies:
                log(INFO, f"【start】轮次{current_round}无客户端回复")
                continue
            
            # 处理回复
            updates = self._process_replies(replies)
            
            # 聚合更新
            aggregated_arrays, agg_metrics = self._aggregate_updates(updates)
            
            if aggregated_arrays:
                result.arrays = aggregated_arrays
                if agg_metrics:
                    result.train_metrics_clientapp[current_round] = agg_metrics
            
            # 全局评估
            if evaluate_fn:
                eval_result = evaluate_fn(current_round, self.current_arrays)
                if eval_result:
                    log(INFO, f"【start】轮次{current_round}评估结果：准确率={eval_result.get('accuracy', 0):.4f}, 损失={eval_result.get('loss', 0):.4f}")
                    result.evaluate_metrics_serverapp[current_round] = eval_result

        # 保存日志（补充独立定价明细）
        if self.run_dir:
            Path(self.run_dir).mkdir(parents=True, exist_ok=True)
            
            # 保存客户端时延日志（含成本/定价）
            client_log_path = f"{self.run_dir}/client_training_log.json"
            with open(client_log_path, "w", encoding="utf-8") as f:
                json.dump(self.client_latency_log, f, indent=2, ensure_ascii=False)
            
            # 保存轮次统计
            round_stats_path = f"{self.run_dir}/round_stats.json"
            with open(round_stats_path, "w", encoding="utf-8") as f:
                json.dump(self.round_latency_stats, f, indent=2, ensure_ascii=False)
            
            # 保存评估指标
            metrics = {}
            for round_num, record in result.evaluate_metrics_serverapp.items():
                metrics[int(round_num)] = {
                    "accuracy": float(record.get("accuracy", 0.0)),
                    "loss": float(record.get("loss", 0.0))
                }
            
            metrics_path = f"{self.run_dir}/evaluation_metrics.json"
            with open(metrics_path, "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2, ensure_ascii=False)
            
            # 保存定价和服务器代价日志（补充独立定价明细）
            pricing_log_path = f"{self.run_dir}/client_pricing_log.json"
            pricing_data = {
                "round_client_cost": self.round_client_cost,
                "round_client_price": self.round_client_price,
                "round_selected_clients": self.selected_clients_per_round,
                "selected_clients_cost_per_round": self.selected_clients_cost_per_round,
                "selected_clients_price_per_round": self.selected_clients_price_per_round,  # 新增定价明细
                "round_total_price": self.round_total_price,
                "price_multiplier": self.price_multiplier,  # 新增定价乘数
                # 服务器代价相关字段（不变）
                "cost_weight_alpha": self.cost_weight_alpha,
                "round_server_cost_fedavg": self.round_server_cost_fedavg,
                "total_server_cost_fedavg": self.total_server_cost_fedavg
            }
            with open(pricing_log_path, "w", encoding="utf-8") as f:
                json.dump(pricing_data, f, indent=2, ensure_ascii=False)
            
            log(INFO, f"【start】FedAvg日志已保存至：{self.run_dir}")
            log(INFO, f"【start】FedAvg独立定价及服务器代价日志已保存至：{pricing_log_path}")

        log(INFO, f"\n===== 同步联邦学习完成（FedAvg算法，独立定价×{self.price_multiplier}） =====")
        log(INFO, f"最终模型版本: v{self.global_version}")
        
        final_accuracy = result.evaluate_metrics_serverapp.get(num_rounds, {}).get("accuracy", 0.0)
        log(INFO, f"最终准确率: {final_accuracy:.4f}")
        total_price_sum = sum(self.round_total_price.values())
        log(INFO, f"总定价累计: {total_price_sum:.4f}")
        log(INFO, f"服务器总代价累计 (α={self.cost_weight_alpha}): {self.total_server_cost_fedavg:.4f}")
        
        return result


# ========== 服务器代价对比可视化函数（保持不变） ==========
def plot_comparison_server_cost(
    fedavg_server_cost: Dict[int, float],
    ocspa_server_cost: Dict[int, float],
    cost_weight_alpha: float,
    save_dir: str = "fl_comparison_results"
) -> None:
    """
    绘制双策略服务器代价随轮次变化对比图
    :param fedavg_server_cost: FedAvg每轮服务器代价 {轮次: 代价}
    :param ocspa_server_cost: OCSPA每轮服务器代价 {轮次: 代价}
    :param cost_weight_alpha: 成本权重α
    :param save_dir: 保存目录
    """
    try:
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["SimHei"]  # 支持中文
        plt.rcParams["axes.unicode_minus"] = False
        
        # 创建保存目录
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        # 轮次对齐
        all_rounds = sorted(set(list(fedavg_server_cost.keys()) + list(ocspa_server_cost.keys())))
        fedavg_values = [fedavg_server_cost.get(round_num, 0.0) for round_num in all_rounds]
        ocspa_values = [ocspa_server_cost.get(round_num, 0.0) for round_num in all_rounds]
        
        # 绘图
        plt.figure(figsize=(10, 6))
        plt.plot(all_rounds, fedavg_values, marker='o', color='#F18F01', label='FedAvg', linewidth=2)
        plt.plot(all_rounds, ocspa_values, marker='s', color='#2E86AB', label='AsyncFedAvgOCSPA', linewidth=2)
        
        # 图表配置
        plt.title(f'双策略服务器代价对比 (α={cost_weight_alpha})', fontsize=14, fontweight='bold')
        plt.xlabel('训练轮次', fontsize=12)
        plt.ylabel('服务器代价', fontsize=12)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # 保存图片
        save_path = f"{save_dir}/comparison_server_cost_alpha_{cost_weight_alpha}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        log(INFO, f"服务器代价对比图已保存至: {save_path}")
        
    except ImportError:
        log(INFO, "【可视化】缺少matplotlib库，无法绘制服务器代价对比图，请安装: pip install matplotlib")
    except Exception as e:
        log(INFO, f"【可视化】绘制服务器代价对比图失败: {str(e)}")