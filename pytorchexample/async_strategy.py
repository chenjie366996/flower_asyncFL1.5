import time
import random
import uuid
import threading
import json
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional, Dict, List, Tuple
from logging import INFO
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
from flwr.common import log
from flwr.serverapp import Grid
from flwr.serverapp.strategy import FedAvg, Result
import math


def worker(
    grid: Grid,
    strategy: "AsyncFedAvgOCSPA",
    stop_event: threading.Event,
    task_queue: list
):
    """线程池工作线程：并行处理任务队列中的任务"""
    log(INFO, f"【工作线程 {threading.current_thread().name}】启动")
    while not stop_event.is_set():
        try:
            if task_queue:
                with strategy.queue_lock:
                    client_id, msg = task_queue.pop(0)
                
                replies = grid.send_and_receive(messages=[msg], timeout=60)
                if replies and isinstance(replies, list):
                    with strategy.queue_lock:
                        for reply in replies:
                            strategy._process_reply(reply)
                continue
            
            time.sleep(0.5)
        except Exception as e:
            log(INFO, f"【工作线程 {threading.current_thread().name}】错误: {str(e)}")
            time.sleep(1.0)
    log(INFO, f"【工作线程 {threading.current_thread().name}】已停止")


class AsyncFedAvgOCSPA(FedAvg):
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
        log(INFO, f"          │       ├── 参与比例: 训练(1.0) | 评估(0.5)")
        log(INFO, f"          │       ├── 最小节点数: 训练(2) | 评估(2)")
        log(INFO, "          └── 记录键值:")
        log(INFO, "                  ├── 权重依据: 'num-examples'")
        log(INFO, "                  ├── 模型键: 'arrays'")
        log(INFO, "                  └── 配置键: 'config'")

    def __init__(self, 
                 k: int = 3, 
                 num_supernodes: int = 10, 
                 stale_threshold: int = 500, 
                 max_workers: int = 50,
                 lr: float = 0.1,
                 lr_decay: float = 0.95,
                 eta_max: float = 5.0,  # AOI_of_client最大允许值（公平性约束）
                 tau_max: float = 5.0,  # AOI_of_update最大允许值（陈旧性约束）
                 lyapunov_V: float = 10.0,
                 cost_weight_alpha: float = 0.1,
                 max_selected_K: int = 10,
                 max_aggregate_M: int = 10,
                 cost_calibrate_xi: float = 1.0,
                 *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.k = k
        self.global_version = 0
        self.pending_updates = []
        self.best_acc_so_far = 0.0
        self.num_supernodes = num_supernodes
        self.stale_threshold = stale_threshold
        self.save_path = None
        self.run_dir = None
        self.queue_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.task_queue = []
        self.max_workers = max_workers
        self.executor = None
        self.current_arrays = None
        self.learning_rate = lr
        self.lr_decay = lr_decay

        # 时延统计变量
        self.round_latency_stats = {}  # {轮次: {"max_client_latency": 0.0, "aggregate_latency": 0.0}}
        self.client_latency_log = []  # 客户端时延明细日志
        self.current_round = 0  # 当前轮次标记

        # AOI指标变量（公式7和公式8）
        self.all_client_ids = set()  # 所有客户端ID集合
        self.aoi_client = {}  # {client_id: 当前AOI_of_client值}（公式7）
        self.aoi_client_per_round = []  # 每轮AOI_of_client快照
        self.aoi_update = {}  # {client_id: 当前AOI_of_update值}（公式8）
        self.aoi_update_per_round = []  # 每轮AOI_of_update快照
        self.current_aggregated_clients = set()  # 当前轮被聚合的客户端ID

        # 虚拟队列相关（公式18、20）
        self.eta_max = eta_max  # 公平性约束阈值（公式18）
        self.tau_max = tau_max  # 陈旧性约束阈值（公式20）
        self.fairness_queue = {}  # {client_id: H_n(t)} 公平性队列
        self.staleness_queue = {}  # {client_id: Q_n(t)} 陈旧队列
        self.fairness_queue_per_round = []  # 每轮H队列快照
        self.staleness_queue_per_round = []  # 每轮Q队列快照
        self.current_selected_states = {}  # {client_id: a_n^t} 本轮选择状态（1=选中）
        self.current_aggregate_states = {}  # {client_id: b_n^t} 本轮聚合状态（1=聚合）

        # 新增：客户端状态管理（核心改造）
        self.client_state = {}  # {client_id: "idle"|"busy"} 客户端状态：空闲/忙碌
        self.client_pending_task = {}  # {client_id: task_id} 客户端当前挂起的任务ID
        self.state_lock = threading.Lock()  # 状态管理锁

        # 初始化用于记录AOI事件的列表
        self.selected_states_per_round = []  # 记录每轮aₙᵗ（选择状态）
        self.aggregate_states_per_round = []  # 记录每轮bₙᵗ（聚合状态）

        # 历史D^t记录（用于公式14计算）
        self.historical_D = []  # 存储每轮的D^t值，格式：[D^1, D^2, ..., D^{t-1}]
        self.historical_D_dict = {}  # 存储每轮的D^t字典，格式：{round: D^t}
        # OCSPA算法核心参数（遵循文档Stackelberg博弈定价规则）
        self.V = lyapunov_V
        self.cost_alpha = cost_weight_alpha
        self.K_max = max_selected_K
        self.M_max = max_aggregate_M
        self.xi = cost_calibrate_xi

        # 服务器侧模拟客户端异构参数存储
        self.client_hetero_params = {}  # {client_id: {"flops": ..., "uplink_bw": ..., "uplink_snr": ...}}
        # OCSPA算法中间结果存储（每轮）
        self.round_client_latency = {}  # {round: {client_id: {"comm": ..., "compute": ..., "total": ...}}}
        self.round_client_cost = {}     # {round: {client_id: cₙᵗ}}（文档公式：cₙᵗ=ξ/Tₙᵗ）
        self.round_theta = {}           # {round: {client_id: θₙᵗ}}（选择价值：θₙᵗ=Hₙ(t-1)(Aₙ(t-1)+1)/(Vα)）
        self.round_beta = {}            # {round: {client_id: βₙᵗ}}（βₙᵗ=cₙᵗ-θₙᵗ）
        self.round_price = {}           # {round: {client_id: pₙᵗ}}（Nash均衡定价：pₙᵗ=θₙᵗ+min(0,β^t[K])，且p≥c）
        self.round_selection_priority = {}  # {round: {client_id: gₙᵗ}}（gₙᵗ=θₙᵗ-pₙᵗ）

        # ========== 新增：总定价相关变量（遵循文档"选中客户端定价求和"规则） ==========
        self.round_selected_clients = {}  # {轮次: 选中参与训练的客户端ID列表（Sᵗ集合）}
        self.selected_clients_price_per_round = {}  # {轮次: {client_id: pₙᵗ}}（选中客户端个体定价）
        self.round_total_price_ocspa = {}  # {轮次: 总定价（选中客户端pₙᵗ之和）}

        # ========== 新增：服务器代价相关变量（核心改造） ==========
        self.round_server_cost_ocspa = {}  # {轮次: 每轮服务器代价（聚合时延×(1-α) + 总定价×α）}
        self.total_server_cost_ocspa = 0.0  # 累计所有轮次服务器总代价

        log(INFO, f"初始化异步策略: 陈旧阈值={stale_threshold}, 客户端总数={num_supernodes}, "
                  f"并行线程数={max_workers}, 初始学习率={lr}, "
                  f"eta_max={eta_max}, tau_max={tau_max}")
        log(INFO, f"OCSPA参数（遵循文档Stackelberg博弈定价）: V={lyapunov_V}, α={cost_weight_alpha}, "
                  f"K_max={max_selected_K}, M_max={max_aggregate_M}, ξ={cost_calibrate_xi}")

    def set_save_path_and_run_dir(self, path, run_dir):
        self.save_path = path
        self.run_dir = run_dir

    def _init_client_hetero_params(self, client_id: str, config: ConfigRecord):
        """初始化客户端异构参数（服务器侧模拟，与文档一致）"""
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
            "data_size": np.random.randint(500, 2000)  # 模拟数据集大小
        }

    def _calculate_communication_latency(self, model_size: int, downlink_bw: int, uplink_bw: float, 
                                         downlink_snr: float, uplink_snr: float) -> float:
        """计算通信时延（遵循文档公式，含下行+上行）"""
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
        """计算计算时延（遵循文档：Shifted Exponential分布模拟抖动）"""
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
        """计算客户端总时延Tₙᵗ（通信+计算，与文档一致）"""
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

    def _ocspa_pricing_selection(self, server_round: int, config: ConfigRecord) -> List[str]:
            """OCSPA定价-选择核心逻辑（严格遵循文档Stackelberg博弈+Nash均衡定价规则）"""
            log(INFO, f"\n===== 【OCSPA定价】轮次{server_round}开始计算（遵循文档博弈定价规则） =====")
            
            # 1. 计算选择价值θₙᵗ（文档公式：θₙᵗ = (Hₙ(t-1) * (Aₙ(t-1)+1)) / (V * α)）
            theta = {}
            for cid in self.all_client_ids:
                H_n = self.fairness_queue.get(cid, 0.0)  # 公平性队列前值
                A_n = self.aoi_client.get(cid, 0)  # AOI_of_client前值
                denominator = self.V * self.cost_alpha
                theta_val = (H_n * (A_n + 1)) / denominator if denominator != 0 else 0.0
                theta[cid] = theta_val
            self.round_theta[server_round] = theta.copy()
            log(INFO, f"【步骤1】计算选择价值θₙᵗ完成：{ {cid: round(v,4) for cid,v in theta.items()} }")

            # 2. 计算客户端成本cₙᵗ（文档公式：cₙᵗ = ξ / Tₙᵗ，Tₙᵗ为总时延）
            client_latency = {}
            client_cost = {}
            for cid in self.all_client_ids:
                latency = self._compute_client_latency(cid, config)
                client_latency[cid] = latency
                total_latency = latency["total"] if latency["total"] > 0 else 1e-6  # 避免除0
                cost_val = self.xi / total_latency  # 成本与时延成反比
                client_cost[cid] = cost_val
            self.round_client_latency[server_round] = client_latency.copy()
            self.round_client_cost[server_round] = client_cost.copy()
            log(INFO, f"【步骤2】计算客户端成本cₙᵗ完成：{ {cid: round(v,4) for cid,v in client_cost.items()} }")

            # 3. 计算βₙᵗ并排序（文档公式：βₙᵗ = cₙᵗ - θₙᵗ）
            beta = {}
            for cid in self.all_client_ids:
                beta_val = client_cost[cid] - theta[cid]
                beta[cid] = beta_val
            self.round_beta[server_round] = beta.copy()
            
            # 取β^t的第K_max小值作为阈值β^t[K]
            sorted_beta_items = sorted(beta.items(), key=lambda x: x[1])
            beta_k = sorted_beta_items[min(self.K_max - 1, len(sorted_beta_items) - 1)][1] if sorted_beta_items else 0.0
            log(INFO, f"【步骤3】计算βₙᵗ完成，排序后：{sorted_beta_items}，β^t[K_max]={round(beta_k,4)}")

            # 4. 计算Nash均衡定价pₙᵗ（文档定理2：pₙᵗ=θₙᵗ+min(0,β^t[K])，且p≥cₙᵗ）
            price = {}
            min_beta_k = min(0.0, beta_k)
            for cid in self.all_client_ids:
                p_temp = theta[cid] + min_beta_k
                p_val = max(p_temp, client_cost[cid])  # 确保报价不低于成本（非负效用）
                price[cid] = p_val
            self.round_price[server_round] = price.copy()
            log(INFO, f"【步骤4】Nash均衡定价pₙᵗ完成：{ {cid: round(v,4) for cid,v in price.items()} }")

            # 5. 计算选择优先级gₙᵗ（文档公式：gₙᵗ = θₙᵗ - pₙᵗ）
            priority = {}
            for cid in self.all_client_ids:
                g_val = theta[cid] - price[cid]
                priority[cid] = g_val
            self.round_selection_priority[server_round] = priority.copy()
            log(INFO, f"【步骤5】计算选择优先级gₙᵗ完成：{ {cid: round(v,4) for cid,v in priority.items()} }")

            # 6. 选择客户端：按优先级降序排序，取前K_max个（仅选空闲客户端，文档定理1）
            sorted_all_clients = sorted(self.all_client_ids, key=lambda x: priority[x], reverse=True)
            selected_clients = sorted_all_clients[:self.K_max]

            # 确保选中的是空闲客户端（补充空闲客户端）
            with self.state_lock:
                idle_selected = [cid for cid in selected_clients if self.client_state.get(cid) == "idle"]
                log(INFO, f"【步骤6】初步选中客户端{selected_clients}，其中空闲状态：{idle_selected}（共{len(idle_selected)}个）")
                if len(idle_selected) < self.K_max:
                    remaining_idle = [
                        cid for cid in sorted_all_clients
                        if self.client_state.get(cid) == "idle" and cid not in idle_selected
                    ]
                    supplement_count = self.K_max - len(idle_selected)
                    idle_selected.extend(remaining_idle[:supplement_count])
            
            # ========== 新增：计算本轮总定价（文档规则：选中客户端pₙᵗ之和） ==========
            self.round_selected_clients[server_round] = idle_selected  # 记录选中客户端集合Sᵗ
            # 提取选中客户端的个体定价并求和
            selected_price_dict = {cid: price[cid] for cid in idle_selected}
            self.selected_clients_price_per_round[server_round] = selected_price_dict.copy()
            current_total_price = sum(selected_price_dict.values())
            self.round_total_price_ocspa[server_round] = current_total_price
            
            # 日志输出定价结果（贴合文档）
            log(INFO, f"【OCSPA定价】轮次{server_round}：选中客户端{idle_selected}，个体定价{ {cid: round(v,4) for cid,v in selected_price_dict.items()} }")
            log(INFO, f"【OCSPA定价】轮次{server_round}总定价（选中客户端pₙᵗ之和）：{current_total_price:.4f}")
            log(INFO, f"===== 【OCSPA定价】轮次{server_round}完成，最终选中{len(idle_selected)}个客户端 =====")
            return idle_selected

    def _process_reply(self, reply: Message):
        if not (reply.has_content() and all(k in reply.content for k in ["arrays", "metrics", "config"])):
            log(INFO, "【回复处理】回复缺少必要字段（arrays/metrics/config），跳过")
            return

        content = reply.content
        task_id = content["config"].get("task_id")
        client_id = content["config"].get("client_id")  # 客户端ID
        client_base_version = content["config"].get("global_version", 0)
        current_round = self.current_round  # 关联当前轮次

        # 提取客户端时延数据（仅记录）
        metrics = content["metrics"]
        client_total_latency = metrics.get("client_total_latency", 0.0)
        comm_latency = metrics.get("comm_latency", 0.0)
        compute_latency = metrics.get("compute_latency", 0.0)
        client_flops = metrics.get("client_flops", 0.0)

        # 记录客户端时延明细（补充成本/定价信息，便于追溯）
        self.client_latency_log.append({
            "task_id": task_id,
            "client_id": client_id,
            "round": current_round,
            "comm_latency": float(comm_latency),
            "compute_latency": float(compute_latency),
            "total_latency": float(client_total_latency),
            "client_flops": float(client_flops),
            "client_cost": self.round_client_cost.get(current_round, {}).get(client_id, 0.0),  # 记录成本cₙᵗ
            "client_price": self.round_price.get(current_round, {}).get(client_id, 0.0)  # 记录定价pₙᵗ
        })

        # 更新当前轮次最大客户端时延
        if current_round in self.round_latency_stats:
            if client_total_latency > self.round_latency_stats[current_round]["max_client_latency"]:
                self.round_latency_stats[current_round]["max_client_latency"] = float(client_total_latency)
                log(INFO, f"【回复处理】客户端{client_id}更新轮次{current_round}最大时延: {client_total_latency:.2f}s")

        if not task_id:
            log(INFO, "【回复处理】回复缺少task_id，跳过")
            return

        current_global_version = self.global_version
        version_diff = current_global_version - client_base_version

        if version_diff > self.stale_threshold:
            log(INFO, f"【回复处理】任务{task_id}（基于v{client_base_version}）版本差{version_diff}＞阈值{self.stale_threshold}，过滤")
            # 任务失效，客户端恢复空闲
            with self.state_lock:
                if self.client_state.get(client_id) == "busy" and self.client_pending_task.get(client_id) == task_id:
                    self.client_state[client_id] = "idle"
                    self.client_pending_task[client_id] = None
                    log(INFO, f"【回复处理】任务{task_id}失效，客户端{client_id}恢复空闲状态")
            return

        self.pending_updates.append({
            "task_id": task_id,
            "params": content["arrays"],
            "num_examples": content["metrics"].get("num-examples", 1),
            "base_version": client_base_version,
            "metrics": content["metrics"],
            "receive_time": time.time(),
            "client_id": client_id,
            "config": content["config"]
        })
        log(INFO, f"【回复处理】任务{task_id}存入待聚合队列，当前队列大小: {len(self.pending_updates)}")

    def configure_train(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> tuple[list[Message], list[str]]:
        # 标记当前轮次，初始化时延统计
        self.current_round = server_round
        self.round_latency_stats[server_round] = {"max_client_latency": 0.0, "aggregate_latency": 0.0}
        log(INFO, f"【configure_train】初始化轮次{server_round}时延统计: {self.round_latency_stats[server_round]}")

        try:
            all_client_ids = [str(node_id) for node_id in grid.get_node_ids()]
        except Exception as e:
            log(INFO, f"【configure_train】获取客户端失败: {e}，使用默认ID")
            all_client_ids = [str(i) for i in range(self.num_supernodes)]

        if not all_client_ids:
            log(INFO, f"【configure_train】无可用客户端")
            return [], []

        # 更新客户端集合，初始化新客户端的AOI、队列和状态
        with self.state_lock:
            self.all_client_ids.update(all_client_ids)
            for cid in self.all_client_ids:
                if cid not in self.aoi_client:
                    self.aoi_client[cid] = 0
                if cid not in self.aoi_update:
                    self.aoi_update[cid] = 0
                if cid not in self.fairness_queue:
                    self.fairness_queue[cid] = 0.0
                if cid not in self.staleness_queue:
                    self.staleness_queue[cid] = 0.0
                # 初始化客户端状态为空闲
                if cid not in self.client_state:
                    self.client_state[cid] = "idle"
                    self.client_pending_task[cid] = None
                # 初始化客户端异构参数
                self._init_client_hetero_params(cid, config)

        # OCSPA定价-选择流程（遵循文档规则）
        selected_ids = self._ocspa_pricing_selection(server_round, config)
        log(INFO, f"【configure_train】轮次{server_round}OCSPA选中客户端: {selected_ids}")

        if not selected_ids:
            log(INFO, f"【configure_train】无选中客户端，本轮不分配任务")
            return [], []

        # 标记选中客户端为忙碌状态
        with self.state_lock:
            for cid in selected_ids:
                self.client_state[cid] = "busy"
                task_id = str(uuid.uuid4())
                self.client_pending_task[cid] = task_id

        # 确定aₙᵗ（选择状态）后，更新AOI_of_client（文档公式7）
        self.current_selected_states = {cid: 0 for cid in self.all_client_ids}
        for cid in selected_ids:
            self.current_selected_states[cid] = 1  # 标记为选中（aₙᵗ=1）
        
        for cid in self.all_client_ids:
            a_n_t = self.current_selected_states[cid]
            prev_aoi = self.aoi_client[cid]
            if a_n_t == 1:
                self.aoi_client[cid] = 0  # 被选中→重置为0（公平性保障）
            else:
                self.aoi_client[cid] += 1  # 未被选中→+1（累计不公平）

        # 记录本轮AOI_of_client快照
        self.aoi_client_per_round.append({
            "round": server_round,
            "aoi_client": self.aoi_client.copy()
        })

        # 记录本轮选择状态aₙᵗ
        self.selected_states_per_round.append({
            "round": server_round,
            "selected_states": self.current_selected_states.copy()
        })

        # 构造任务消息
        task_messages = []
        for client_id_str in selected_ids:
            client_id = int(client_id_str)
            task_id = self.client_pending_task[client_id_str]
            task_config = ConfigRecord(config.copy())
            task_config["global_version"] = self.global_version
            task_config["task_id"] = task_id
            task_config["client_id"] = client_id_str

            msg = Message(
                content=RecordDict({"arrays": self.current_arrays, "config": task_config}),
                dst_node_id=client_id,
                message_type="train"
            )
            task_messages.append((client_id, msg))

        return task_messages, selected_ids

    def _batch_send_tasks(self, tasks: List[Tuple[int, Message]]) -> None:
        if not tasks:
            return
        with self.queue_lock:
            self.task_queue.extend(tasks)
        task_ids = [msg[1].content["config"]["task_id"] for msg in tasks]
        log(INFO, f"【_batch_send_tasks】批量发送{len(tasks)}个任务，task_ids: {task_ids}")

    def _weighted_average(self, params_list: List[Dict], weights: List[float]) -> Dict:
        """加权平均聚合（基于数据量权重）"""
        aggregated = {}
        for key in params_list[0].keys():
            aggregated[key] = sum(weights[i] * params_list[i][key] for i in range(len(params_list)))
        return aggregated

    def _aggregate_metrics(self, updates: List[Dict]) -> Dict:
        """聚合客户端指标（基于数据量加权平均）"""
        total_examples = sum(u["num_examples"] for u in updates)
        if total_examples == 0:
            return {"train_loss": 0.0, "num_examples": 0}
        avg_loss = sum(u["num_examples"] * u["metrics"]["train_loss"] for u in updates) / total_examples
        return {"train_loss": avg_loss, "num_examples": total_examples}

    def _compute_optimal_M(self) -> int:
        """计算最优聚合数量M*（仅计算，不修改任何全局状态）"""
        current_round = self.current_round
        # 1. 筛选当前所有有效更新（版本差≤陈旧阈值），加锁保证线程安全
        with self.queue_lock:
            valid_updates = [
                u for u in self.pending_updates
                if self.global_version - u["base_version"] <= self.stale_threshold
            ]
        
        # 若无有效更新，默认返回1（最少聚合1个）
        if not valid_updates:
            log(INFO, f"【_compute_optimal_M】当前无有效更新，默认最优聚合数量M*=1")
            return 1
        
        # 2. 计算每个有效更新的dₙᵗ（严格沿用原始逻辑：用self.aoi_client）
        updates_with_d = []
        historical_len = len(self.historical_D)
        for update in valid_updates:
            client_id = str(update["client_id"])
            # 读取服务器模拟的客户端总时延Tₙᵗ
            latency = self.round_client_latency.get(current_round, {}).get(client_id, {})
            T_n_t = latency.get("total", 0.0) if latency else update["metrics"].get("client_total_latency", 0.0)
            
            # 沿用原始逻辑：dₙᵗ计算用self.aoi_client（公平性AOI）
            delta = self.aoi_client.get(client_id, 0)
            start_idx = max(0, historical_len - delta)
            relevant_D = self.historical_D[start_idx:] if start_idx < historical_len else []
            sum_historical_D = sum(relevant_D)
            
            d_n_t = max(T_n_t - sum_historical_D, 0.0)
            updates_with_d.append((update, d_n_t))
        
        # 3. 按dₙᵗ升序排序（与_do_aggregate逻辑一致）
        updates_with_d.sort(key=lambda x: x[1])
        sorted_valid_updates = [item[0] for item in updates_with_d]
        # 最大可能聚合数量：不超过M_max和有效更新数
        max_possible_M = min(self.M_max, len(sorted_valid_updates))
        if max_possible_M == 0:
            log(INFO, f"【_compute_optimal_M】有效更新不足，默认最优聚合数量M*=1")
            return 1
        
        # 4. 增量计算S值，选择使S最小的M*（与_do_aggregate逻辑一致）
        S_min = float('inf')
        optimal_M = 1  # 初始默认聚合1个
        # 预存上一轮的陈旧性队列和aoi_update（避免使用当前轮可能修改后的值）
        prev_staleness_queue = self.staleness_queue.copy()
        prev_aoi_update = self.aoi_update.copy()
        
        for i in range(max_possible_M):
            # 当前临时聚合集：前i+1个客户端（增量添加）
            current_candidates = sorted_valid_updates[:i+1]
            current_client_ids = [str(u["client_id"]) for u in current_candidates]
            
            # 计算S的第一部分：时延成本 V * max(dₙᵗ)
            current_ds = [updates_with_d[k][1] for k in range(i+1)]
            max_d = max(current_ds) if current_ds else 0.0
            latency_cost = self.V * max_d
            
            # 计算S的第二部分：陈旧性惩罚 ΣQₙ(t-1) * [Aₙ^t*bₙ^t + (Δₙ^t+1)*(1-bₙ^t) - τ_max]
            Q_sum = 0.0
            for cid in current_client_ids:
                Q_n = prev_staleness_queue.get(cid, 0.0)
                A_n = self.aoi_client.get(cid, 0)
                delta_n = prev_aoi_update.get(cid, 0)
                b_n = 1  # 当前候选集中的客户端均标记为聚合（bₙ^t=1）
                term = A_n * b_n + (delta_n + 1) * (1 - b_n) - self.tau_max
                Q_sum += Q_n * term
            
            # 计算当前聚合数量（i+1）的S值
            current_S = latency_cost + Q_sum
            
            # 更新最优M*（若当前S更小）
            if current_S < S_min:
                S_min = current_S
                optimal_M = i + 1  # 聚合数量=当前候选数（i从0开始）
        
        log(INFO, f"【_compute_optimal_M】计算完成：最优聚合数量M*={optimal_M}（S_min={S_min:.4f}，有效更新数={len(valid_updates)}）")
        return optimal_M

    def _do_aggregate(self, use_count: int) -> Tuple[Optional[ArrayRecord], Optional[MetricRecord]]:
        current_round = self.current_round
        self.current_aggregated_clients = set()
        log(INFO, f"\n===== 【_do_aggregate】开始轮次{current_round}的聚合，计划使用{use_count}个更新 =====")

        with self.queue_lock:
            valid_updates = []
            for update in self.pending_updates:
                version_diff = self.global_version - update["base_version"]
                if version_diff <= self.stale_threshold:
                    valid_updates.append(update)
                else:
                    # 失效任务对应的客户端恢复空闲
                    client_id = update["client_id"]
                    with self.state_lock:
                        if self.client_state.get(client_id) == "busy" and self.client_pending_task.get(client_id) == update["task_id"]:
                            self.client_state[client_id] = "idle"
                            self.client_pending_task[client_id] = None
                            log(INFO, f"【_do_aggregate】任务{update['task_id']}失效，客户端{client_id}恢复空闲")

            if len(valid_updates) < use_count:
                log(INFO, f"【_do_aggregate】有效更新{len(valid_updates)}＜需聚合数量{use_count}，跳过本轮聚合")
                self.pending_updates = valid_updates
                return None, None

            # OCSPA聚合集选择策略（沿用原始逻辑：dₙᵗ用aoi_client）
            updates_with_d = []
            historical_len = len(self.historical_D)
            for update in valid_updates:
                client_id = str(update["client_id"])
                # 使用服务器模拟的时延
                latency = self.round_client_latency.get(current_round, {}).get(client_id, {})
                T_n_t = latency.get("total", 0.0) if latency else update["metrics"].get("client_total_latency", 0.0)

                # 原始逻辑：用aoi_client计算delta（不修改）
                delta = self.aoi_client[client_id]
                
                start_idx = max(0, historical_len - delta)
                relevant_D = self.historical_D[start_idx:]
                sum_historical_D = sum(relevant_D)
                
                d_n_t = max(T_n_t - sum_historical_D, 0.0)
                updates_with_d.append((update, d_n_t))

            # 改动1：保存客户端ID→dₙᵗ的映射，筛选dₙᵗ=0的必选客户端
            client_d_mapping = {}
            zero_d_updates = []  # 存储dₙᵗ=0的有效更新（必选）
            for update, d_n_t in updates_with_d:
                client_id = str(update["client_id"])
                client_d_mapping[client_id] = d_n_t
                if d_n_t == 0.0:
                    zero_d_updates.append(update)
                    log(INFO, f"【_do_aggregate】发现dₙᵗ=0的必选客户端：{client_id}（task_id={update['task_id']}）")
            log(INFO, f"【_do_aggregate】共找到{len(zero_d_updates)}个dₙᵗ=0的必选客户端，M_max={self.M_max}")

            # 按dₙᵗ升序排序（原逻辑不变）
            updates_with_d.sort(key=lambda x: x[1])
            sorted_valid_updates = [item[0] for item in updates_with_d]

            # 增量选择聚合集M^t（原OCSPA最优子集选择逻辑不变）
            ocspa_optimal_updates = []
            S_min = float('inf')
            log(INFO, f"【增量聚合S值计算】开始遍历聚合集大小（1~{min(self.M_max, len(sorted_valid_updates))}）")

            for i in range(min(self.M_max, len(sorted_valid_updates))):
                # 当前聚合集：排序后的前i+1个客户端（i从0开始，聚合集大小= i+1）
                current_candidates = sorted_valid_updates[:i+1]
                current_size = len(current_candidates)  # 当前聚合集大小（1,2,...,M_max）
                current_ids = [str(u["client_id"]) for u in current_candidates]  # 当前聚合集的客户端ID
                log(INFO, f"\n【增量聚合S值计算】第{current_size}次尝试：聚合集大小={current_size}，客户端ID={current_ids}")

                # 1. 计算S的第一项：V * max(d_k^t)（时延成本）
                current_d_list = [item[1] for item in updates_with_d[:i+1]]
                max_d = max([max(d, 0.0) for d in current_d_list])  # 确保d非负
                latency_cost = self.V * max_d  # 时延成本项
                log(INFO, f"  1. 时延成本项计算：max(dₙᵗ)={round(max_d,4)}, V={self.V}, 时延成本={round(latency_cost,4)}")

                # 2. 计算S的第二项：陈旧性惩罚
                Q_sum = 0.0
                for cid in self.all_client_ids:
                    b_k_t = 1 if cid in current_ids else 0  # 聚合集内客户端b=1，否则b=0
                    Q_k_prev = self.staleness_queue.get(cid, 0.0)
                    A_k_t = self.aoi_client.get(cid, 0)
                    delta_k_prev = self.aoi_update.get(cid, 0)
                    
                    term_part1 = A_k_t * b_k_t
                    term_part2 = (delta_k_prev + 1) * (1 - b_k_t)
                    term = term_part1 + term_part2 - self.tau_max
                    q_contribution = Q_k_prev * term
                    Q_sum += q_contribution
                
                log(INFO, f"  2. 陈旧性惩罚项总和：{round(Q_sum,4)}")

                # 3. 计算当前聚合集的S值
                current_S = latency_cost + Q_sum
                log(INFO, f"  3. 当前S值：{round(current_S,4)}（历史最小S={round(S_min,4)}）")

                # 4. 更新最优聚合集
                if current_S < S_min:
                    S_min = current_S
                    ocspa_optimal_updates = current_candidates.copy()
                    log(INFO, f"  4. 更新最优聚合集为{current_ids}")
                else:
                    log(INFO, f"  4. 最优聚合集保持不变")

            log(INFO, f"\n【增量聚合S值计算】遍历结束：最小S值={round(S_min,4)}，最优聚合集大小={len(ocspa_optimal_updates)}")

            # 改动2：融合必选客户端和OCSPA最优子集，受M_max约束
            task_id_set = set()
            final_updates = []
            num_count = 0  # 核心修复：提前初始化num_count，默认值为0
            # 第一步：加入所有dₙᵗ=0的必选客户端（不超过M_max）
            for update in zero_d_updates:
                if len(final_updates) >= self.M_max:
                    log(INFO, f"【_do_aggregate】M_max已用尽，跳过部分dₙᵗ=0的客户端")
                    break
                if update["task_id"] not in task_id_set:
                    final_updates.append(update)
                    task_id_set.add(update["task_id"])

            # 第二步：若名额未满，从OCSPA最优子集中补充
            remaining_quota = self.M_max - len(final_updates)  # 剩余名额
            if remaining_quota > 0:
                
                for update in ocspa_optimal_updates:
                    if len(final_updates) >= self.M_max:
                        break
                    if update["task_id"] not in task_id_set:
                        final_updates.append(update)
                        task_id_set.add(update["task_id"])
                        num_count += 1

            log(INFO, f"【_do_aggregate】最终聚合集：dₙᵗ=0客户端{len(zero_d_updates)}个（入选{len(final_updates)-num_count}个），OCSPA补充{num_count}个，总大小{len(final_updates)}")

            # 改动3：使用受M_max约束的最终聚合集
            updates_to_use = final_updates  # 最终聚合集严格≤M_max

            # 确定bₙᵗ（聚合状态）
            for update in updates_to_use:
                client_id = str(update["client_id"])
                self.current_aggregated_clients.add(client_id)

            # 记录bₙᵗ状态
            self.current_aggregate_states = {cid: 0 for cid in self.all_client_ids}
            for cid in self.current_aggregated_clients:
                self.current_aggregate_states[cid] = 1  # 标记为聚合（bₙ^t=1）

            # 立即更新AOI_of_update（文档公式8）
            for cid in self.all_client_ids:
                b_n_t = self.current_aggregate_states[cid]
                prev_aoi = self.aoi_update[cid]
                if b_n_t == 1:
                    self.aoi_update[cid] = self.aoi_client[cid]  # 聚合时重置为当前AOI_of_client
                else:
                    self.aoi_update[cid] += 1  # 未被聚合→+1（累计陈旧性）

            # 聚合完成：被聚合客户端恢复空闲状态
            for update in updates_to_use:
                client_id = update["client_id"]
                task_id = update["task_id"]
                with self.state_lock:
                    if self.client_state.get(client_id) == "busy" and self.client_pending_task.get(client_id) == task_id:
                        self.client_state[client_id] = "idle"
                        self.client_pending_task[client_id] = None

        # 用task_id过滤已聚合的更新
        used_task_ids = {update["task_id"] for update in updates_to_use}

        # 保留未被使用的有效更新
        self.pending_updates = [
            u for u in sorted_valid_updates
            if u["task_id"] not in used_task_ids
        ]
        log(INFO, f"【_do_aggregate】聚合后待处理队列剩余{len(self.pending_updates)}个更新（使用{len(used_task_ids)}个）")

        # 计算dₙᵗ和D^t（文档公式）
        d_list = []
        for update in updates_to_use:
            client_id = str(update["client_id"])
            latency = self.round_client_latency.get(current_round, {}).get(client_id, {})
            T_n_t = latency.get("total", 0.0) if latency else update["metrics"].get("client_total_latency", 0.0)
            delta = self.aoi_update[client_id]
            
            # 计算论文要求的累加范围：j从max(1, t-Δₙᵗ)到t-1
            start_round = max(1, current_round - delta)
            end_round = current_round - 1

            # 累加该范围内的所有D^j
            sum_historical_D = 0.0
            for j in range(start_round, end_round + 1):
                if j in self.historical_D_dict:
                    sum_historical_D += self.historical_D_dict[j]
            
            d_n_t = max(T_n_t - sum_historical_D, 0.0)
            d_list.append(d_n_t)

        D_t = max(d_list) if d_list else 0.0
        self.historical_D.append(D_t)
        self.historical_D_dict[current_round] = D_t

        # 更新轮次时延统计
        if current_round in self.round_latency_stats:
            self.round_latency_stats[current_round]["aggregate_latency"] = D_t

        # ========== 核心改造：计算本轮服务器代价 ==========
        if current_round in self.round_total_price_ocspa:
            aggregate_latency = D_t  # 本轮聚合时延D^t
            total_price = self.round_total_price_ocspa[current_round]  # 本轮总定价
            latency_weight = 1 - self.cost_alpha  # 聚合时延权重(1-α)
            price_weight = self.cost_alpha  # 支付成本权重α
            
            # 服务器代价 = 聚合时延×(1-α) + 总定价×α
            server_cost = aggregate_latency * latency_weight + total_price * price_weight
            self.round_server_cost_ocspa[current_round] = server_cost
            self.total_server_cost_ocspa += server_cost  # 累计总代价
            
            log(INFO, f"【服务器代价计算】轮次{current_round} - 聚合时延：{aggregate_latency:.4f}s，总定价：{total_price:.4f}，成本权重α：{self.cost_alpha}")
            log(INFO, f"【服务器代价计算】轮次{current_round} - 服务器代价：{server_cost:.4f}（累计总代价：{self.total_server_cost_ocspa:.4f}）")

        # 记录AOI_of_update快照
        self.aoi_update_per_round.append({
            "round": current_round,
            "aoi_update": self.aoi_update.copy()
        })

        # 记录本轮聚合状态bₙᵗ
        self.aggregate_states_per_round.append({
            "round": current_round,
            "aggregate_states": self.current_aggregate_states.copy()
        })

        # 按文档公式（18）更新公平性队列Hₙ(t+1)
        for cid in self.all_client_ids:
            H_n_t = self.fairness_queue[cid]
            A_n_t = self.aoi_client[cid]
            a_n_t = self.current_selected_states[cid]
            term = (A_n_t + 1) * (1 - a_n_t)
            new_H = max(H_n_t + term - self.eta_max, 0.0)
            self.fairness_queue[cid] = new_H

        # 按文档公式（20）更新陈旧队列Qₙ(t+1)
        for cid in self.all_client_ids:
            Q_n_t = self.staleness_queue[cid]
            A_n_t = self.aoi_client[cid]
            b_n_t = self.current_aggregate_states[cid]
            delta = self.aoi_update[cid]
            term1 = A_n_t * b_n_t
            term2 = (delta + 1) * (1 - b_n_t)
            new_Q = max(Q_n_t + term1 + term2 - self.tau_max, 0.0)
            self.staleness_queue[cid] = new_Q

        # 记录队列快照
        self.fairness_queue_per_round.append({
            "round": current_round,
            "fairness_queue": self.fairness_queue.copy()
        })
        self.staleness_queue_per_round.append({
            "round": current_round,
            "staleness_queue": self.staleness_queue.copy()
        })

        # OCSPA模型聚合（基于数据量+陈旧度加权）
        # 步骤1：计算所有待聚合客户端的总数据量
        total_data_size = sum(u["num_examples"] for u in updates_to_use)

        # 步骤2：计算每个客户端的权重（数据占比 × 陈旧度反比）
        weights = []
        for u in updates_to_use:
            cid = str(u["client_id"])
            # 文档公式：数据占比 pₙ = 客户端数据量 / 总数据量
            data_ratio = u["num_examples"] / total_data_size if total_data_size > 0 else 1.0 / len(updates_to_use)
            
            # 陈旧度：使用 AOI_of_update（Δₙᵗ），与权重成反比
            staleness_aoi = self.aoi_update.get(cid, 1)  # 避免为0，默认1
            staleness_factor = 1.0 / (1.0 + staleness_aoi)  # 归一化
            
            # 最终权重 = 数据占比 × 陈旧度反比因子
            weight = data_ratio * staleness_factor
            weights.append(weight)

        # 权重归一化（确保总和为1）
        weight_sum = sum(weights)
        if weight_sum > 0:
            weights = [w / weight_sum for w in weights]
        else:
            weights = [1.0 / len(updates_to_use) for _ in updates_to_use]

        try:
            params_list = [u["params"].to_torch_state_dict() for u in updates_to_use]
            aggregated_delta = self._weighted_average(params_list, weights)
        except Exception as e:
            log(INFO, f"【_do_aggregate】参数增量聚合失败：{e}")
            return None, None

        try:
            old_global_params = self.current_arrays.to_torch_state_dict()
            new_global_params = {
                key: old_global_params[key] + self.learning_rate * aggregated_delta[key]
                for key in old_global_params.keys()
            }
            aggregated_arrays = ArrayRecord(new_global_params)
        except Exception as e:
            log(INFO, f"【_do_aggregate】全局模型迭代更新失败：{e}")
            return None, None

        agg_metrics = self._aggregate_metrics(updates_to_use)
        self.global_version += 1
        self.current_arrays = aggregated_arrays
        self.learning_rate *= self.lr_decay
        log(INFO, f"【_do_aggregate】轮次{current_round}聚合完成：全局版本升级至v{self.global_version}，当前学习率={self.learning_rate:.4f}")

        return aggregated_arrays, MetricRecord(agg_metrics)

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
        log(INFO, "\n===== 启动异步联邦学习（OCSPA算法，遵循文档Stackelberg博弈定价） =====")
        self._log_strategy_start_info(num_rounds, initial_arrays, train_config, evaluate_config)
        
        train_config = ConfigRecord() if not train_config else train_config
        evaluate_config = ConfigRecord() if not evaluate_config else evaluate_config
        result = Result()
        t_start = time.time()
        self.current_arrays = initial_arrays
        log(INFO, f"【start】初始模型已加载，开始训练（总轮数={num_rounds}）")

        # 启动工作线程池
        self.executor = ThreadPoolExecutor(max_workers=self.max_workers)
        for _ in range(self.max_workers):
            self.executor.submit(
                worker,
                grid=grid,
                strategy=self,
                stop_event=self.stop_event,
                task_queue=self.task_queue
            )
        log(INFO, f"【start】已启动{self.max_workers}个工作线程")

        # 初始评估
        if evaluate_fn:
            initial_eval = evaluate_fn(0, initial_arrays)
            if initial_eval:
                log(INFO, f"【start】初始评估结果：准确率={initial_eval.get('accuracy', 0):.4f}, 损失={initial_eval.get('loss', 0):.4f}")
                result.evaluate_metrics_serverapp[0] = initial_eval

        # 主训练循环
        for current_round in range(1, num_rounds + 1):
            log(INFO, f"\n===== 【start】开始第{current_round}/{num_rounds}轮 =====")
            
            # 1. 生成训练任务并发送（原始逻辑不变）
            train_tasks, selected_ids = self.configure_train(
                current_round, self.current_arrays, train_config, grid
            )
            self._batch_send_tasks(train_tasks)
            log(INFO, f"【start】轮次{current_round}已发送{len(train_tasks)}个训练任务")

            # 2. 计算最优M*并等待有效更新
            optimal_M = self._compute_optimal_M()
            wait_timeout = 660  # 单位：秒
            start_wait_time = time.time()
            log(INFO, f"【start】等待{optimal_M}个有效更新（超时{wait_timeout}秒），当前待聚合队列大小: {len(self.pending_updates)}")

            # 等待有效更新数量达到M*（或超时）
            while not self.stop_event.is_set():
                with self.queue_lock:
                    valid_count = sum(1 for u in self.pending_updates if self.global_version - u["base_version"] <= self.stale_threshold)
                    if valid_count >= optimal_M or (time.time() - start_wait_time) >= wait_timeout:
                        actual_use_count = min(optimal_M, valid_count)
                        log(INFO, f"【start】等待结束：有效更新{valid_count}个，实际聚合数量{actual_use_count}个（超时={time.time()-start_wait_time>=wait_timeout}）")
                        break
                time.sleep(1.0)

            # 3. 执行聚合
            aggregated_arrays, agg_metrics = self._do_aggregate(actual_use_count)
            if aggregated_arrays:
                result.arrays = aggregated_arrays
                if agg_metrics:
                    result.train_metrics_clientapp[current_round] = agg_metrics
                    log(INFO, f"【start】轮次{current_round}训练指标：平均损失={agg_metrics.get('train_loss', 0):.4f}")

            # 全局评估
            if evaluate_fn:
                eval_result = evaluate_fn(current_round, self.current_arrays)
                if eval_result:
                    log(INFO, f"【start】轮次{current_round}评估结果：准确率={eval_result.get('accuracy', 0):.4f}, 损失={eval_result.get('loss', 0):.4f}")
                    result.evaluate_metrics_serverapp[current_round] = eval_result

        # 训练结束后清理
        self.stop_event.set()
        self.executor.shutdown(wait=True, cancel_futures=False)
        log(INFO, "【start】所有工作线程已正常关闭")

        # 保存所有统计文件（补充总定价+服务器代价日志）
        if self.run_dir:
            # 原有日志保存
            client_latency_path = f"{self.run_dir}/client_latency_log.json"
            with open(client_latency_path, "w", encoding="utf-8") as f:
                json.dump(self.client_latency_log, f, indent=2, ensure_ascii=False)
            
            round_latency_path = f"{self.run_dir}/round_latency_stats.json"
            with open(round_latency_path, "w", encoding="utf-8") as f:
                json.dump(self.round_latency_stats, f, indent=2, ensure_ascii=False)
            
            aoi_client_path = f"{self.run_dir}/aoi_client_per_round.json"
            with open(aoi_client_path, "w", encoding="utf-8") as f:
                json.dump(self.aoi_client_per_round, f, indent=2, ensure_ascii=False)
            
            aoi_update_path = f"{self.run_dir}/aoi_update_per_round.json"
            with open(aoi_update_path, "w", encoding="utf-8") as f:
                json.dump(self.aoi_update_per_round, f, indent=2, ensure_ascii=False)
            
            h_queue_path = f"{self.run_dir}/fairness_queue_per_round.json"
            with open(h_queue_path, "w", encoding="utf-8") as f:
                json.dump(self.fairness_queue_per_round, f, indent=2, ensure_ascii=False)
            
            q_queue_path = f"{self.run_dir}/staleness_queue_per_round.json"
            with open(q_queue_path, "w", encoding="utf-8") as f:
                json.dump(self.staleness_queue_per_round, f, indent=2, ensure_ascii=False)
            
            # OCSPA算法日志保存（补充定价+总定价+服务器代价信息）
            ocspa_log_path = f"{self.run_dir}/ocspa_algorithm_log.json"
            with open(ocspa_log_path, "w", encoding="utf-8") as f:
                json.dump({
                    "round_theta": self.round_theta,
                    "round_beta": self.round_beta,
                    "round_client_latency": self.round_client_latency,
                    "round_client_cost": self.round_client_cost,
                    "round_price": self.round_price,
                    "round_selection_priority": self.round_selection_priority,
                    "round_selected_clients": self.round_selected_clients,
                    "selected_clients_price_per_round": self.selected_clients_price_per_round,
                    "round_total_price_ocspa": self.round_total_price_ocspa,
                    "round_server_cost_ocspa": self.round_server_cost_ocspa,  # 新增服务器代价
                    "total_server_cost_ocspa": self.total_server_cost_ocspa,  # 新增累计代价
                    "cost_weight_alpha": self.cost_alpha  # 新增成本权重α
                }, f, indent=2, ensure_ascii=False)
            log(INFO, f"【start】OCSPA算法日志（含总定价+服务器代价）已保存至：{ocspa_log_path}")

            # 新增：总定价统计日志
            total_price_stats = {
                "round_total_price": self.round_total_price_ocspa,
                "total_price_sum": sum(self.round_total_price_ocspa.values()),
                "avg_total_price": sum(self.round_total_price_ocspa.values()) / len(self.round_total_price_ocspa) if self.round_total_price_ocspa else 0.0,
                "max_total_price": max(self.round_total_price_ocspa.values()) if self.round_total_price_ocspa else 0.0,
                "min_total_price": min(self.round_total_price_ocspa.values()) if self.round_total_price_ocspa else 0.0
            }
            total_price_stats_path = f"{self.run_dir}/ocspa_total_price_stats.json"
            with open(total_price_stats_path, "w", encoding="utf-8") as f:
                json.dump(total_price_stats, f, indent=2, ensure_ascii=False)
            log(INFO, f"【start】OCSPA总定价统计日志已保存至：{total_price_stats_path}")

            # 新增：服务器代价统计日志
            server_cost_stats = {
                "round_server_cost": self.round_server_cost_ocspa,
                "total_server_cost": self.total_server_cost_ocspa,
                "avg_server_cost": self.total_server_cost_ocspa / len(self.round_server_cost_ocspa) if self.round_server_cost_ocspa else 0.0,
                "max_server_cost": max(self.round_server_cost_ocspa.values()) if self.round_server_cost_ocspa else 0.0,
                "min_server_cost": min(self.round_server_cost_ocspa.values()) if self.round_server_cost_ocspa else 0.0,
                "cost_weight_alpha": self.cost_alpha
            }
            server_cost_stats_path = f"{self.run_dir}/ocspa_server_cost_stats.json"
            with open(server_cost_stats_path, "w", encoding="utf-8") as f:
                json.dump(server_cost_stats, f, indent=2, ensure_ascii=False)
            log(INFO, f"【start】OCSPA服务器代价统计日志已保存至：{server_cost_stats_path}")

        log(INFO, f"\n===== 异步联邦学习完成（OCSPA算法，遵循文档博弈定价） =====")
        log(INFO, f"总耗时: {time.time() - t_start:.2f}秒")
        log(INFO, f"最终全局模型版本: v{self.global_version}")
        log(INFO, f"总定价累计: {sum(self.round_total_price_ocspa.values()):.4f}")
        log(INFO, f"服务器代价累计: {self.total_server_cost_ocspa:.4f}（成本权重α={self.cost_alpha}）")
        return result