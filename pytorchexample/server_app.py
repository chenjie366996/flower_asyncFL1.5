import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from pathlib import Path
from flwr.common import log
from logging import INFO
import json
# 关键修复：导入缺失的类型注解
from typing import Dict, List, Tuple, Optional, Callable

# 导入原有模块和策略
from pytorchexample.task import Net, load_centralized_dataset, test
from pytorchexample.async_strategy import AsyncFedAvgOCSPA
from pytorchexample.fedavg_strategy import SyncFedAvg

# 双策略指标记录（避免全局变量冲突）
# OCSPA指标
rounds_ocspa = []
global_accuracies_ocspa = []
global_losses_ocspa = []
# FedAvg指标
rounds_fedavg = []
global_accuracies_fedavg = []
global_losses_fedavg = []

app = ServerApp()

@app.main()
def main(grid: Grid, context: Context) -> None:
    """双策略对比主流程：先OCSPA异步训练，后FedAvg同步训练，最后生成对比图"""
    # 读取公共配置参数
    num_supernodes = context.run_config.get("num-supernodes", 10)
    num_rounds = context.run_config["num-server-rounds"]
    fraction_evaluate = context.run_config["fraction-evaluate"]
    unified_lr = context.run_config["learning-rate"]
    alpha = context.run_config["alpha"]
    k = context.run_config.get("k", 5)
    agg_lr_decay = context.run_config.get("agg-lr-decay", 1.00)
    
    # OCSPA专属参数
    eta_max = context.run_config["eta_max"]
    tau_max = context.run_config["tau_max"]
    lyapunov_V = context.run_config["lyapunov_V"]
    cost_weight_alpha = context.run_config["cost_weight_alpha"]  # 服务器代价权重α
    max_selected_K = context.run_config["max_selected_K"]
    max_aggregate_M = context.run_config["max_aggregate_M"]
    cost_calibrate_xi = context.run_config["cost_calibrate_xi"]

    # 创建总对比结果目录
    total_compare_dir = Path("fl_comparison_results")
    total_compare_dir.mkdir(exist_ok=True)

    # ====================== 第一步：执行OCSPA异步策略 ======================
    print("\n" + "="*60)
    print("开始执行OCSPA异步联邦学习策略（SA-AFL）")
    print("="*60)
    ocspa_run_dir = Path("async_fl_results_ocspa")
    ocspa_run_dir.mkdir(exist_ok=True)

    # 初始化OCSPA策略
    global_model_ocspa = Net()
    arrays_ocspa = ArrayRecord(global_model_ocspa.state_dict())
    
    strategy_ocspa = AsyncFedAvgOCSPA(
        k=k,
        fraction_evaluate=fraction_evaluate,
        num_supernodes=num_supernodes,
        lr=unified_lr,
        lr_decay=agg_lr_decay,
        eta_max=eta_max,
        tau_max=tau_max,
        lyapunov_V=lyapunov_V,
        cost_weight_alpha=cost_weight_alpha,  # 传递服务器代价权重α
        max_selected_K=max_selected_K,
        max_aggregate_M=max_aggregate_M,
        cost_calibrate_xi=cost_calibrate_xi
    )
    strategy_ocspa.set_save_path_and_run_dir(ocspa_run_dir, str(ocspa_run_dir))

    # 启动OCSPA训练（使用OCSPA专属评估函数）
    result_ocspa = strategy_ocspa.start(
        grid=grid,
        initial_arrays=arrays_ocspa,
        train_config=ConfigRecord({
            "lr": unified_lr,
            "alpha": alpha,
            "model_param_size": context.run_config["model_param_size"],
            "fpo_per_minibatch": context.run_config["fpo_per_minibatch"],
            "downlink_bandwidth": context.run_config["downlink_bandwidth"],
            "downlink_snr": context.run_config["downlink_snr"],
            "compute_jitter_factor": context.run_config["compute_jitter_factor"],
            "compute_lognorm_mean": context.run_config["compute_lognorm_mean"],
            "compute_lognorm_sigma": context.run_config["compute_lognorm_sigma"],
            "min_flops": context.run_config["min_flops"],
            "max_flops": context.run_config["max_flops"],
            "uplink_bandwidth_min": context.run_config["uplink_bandwidth_min"],
            "uplink_bandwidth_max": context.run_config["uplink_bandwidth_max"],
            "uplink_snr_min": context.run_config["uplink_snr_min"],
            "uplink_snr_max": context.run_config["uplink_snr_max"],
            "local-epochs": context.run_config["local-epochs"],
            "batch-size": context.run_config["batch-size"]
        }),
        num_rounds=num_rounds,
        evaluate_fn=lambda r, a: global_evaluate_ocspa(r, a),  # 绑定OCSPA指标
    )

    # 保存OCSPA最终模型
    torch.save(result_ocspa.arrays.to_torch_state_dict(), ocspa_run_dir / "final_model_ocspa.pt")
    
    # OCSPA特有可视化（保留你原有的所有OCSPA可视化）
    plot_metrics(rounds_ocspa, global_accuracies_ocspa, global_losses_ocspa, 
                alpha, ocspa_run_dir, strategy_name="OCSPA（异步）", suffix="ocspa")
    plot_latency_metrics(strategy_ocspa.round_latency_stats, ocspa_run_dir, 
                        strategy_ocspa, strategy_name="OCSPA（异步）", suffix="ocspa")
    
    if hasattr(strategy_ocspa, "aoi_client_per_round") and strategy_ocspa.aoi_client_per_round:
        plot_aoi_metrics(strategy_ocspa.aoi_client_per_round, strategy_ocspa.aoi_update_per_round, 
                        ocspa_run_dir, suffix="ocspa")
    
    if hasattr(strategy_ocspa, "fairness_queue_per_round") and strategy_ocspa.fairness_queue_per_round:
        plot_virtual_queues(
            strategy_ocspa.fairness_queue_per_round,
            strategy_ocspa.staleness_queue_per_round,
            ocspa_run_dir,
            eta_max,
            tau_max,
            suffix="ocspa"
        )
    
    if (hasattr(strategy_ocspa, "aoi_client_per_round") and strategy_ocspa.aoi_client_per_round and
        hasattr(strategy_ocspa, "aoi_update_per_round") and strategy_ocspa.aoi_update_per_round and
        hasattr(strategy_ocspa, "selected_states_per_round") and strategy_ocspa.selected_states_per_round and
        hasattr(strategy_ocspa, "aggregate_states_per_round") and strategy_ocspa.aggregate_states_per_round):
        plot_typical_client_aoi_timeline(
            aoi_client_per_round=strategy_ocspa.aoi_client_per_round,
            aoi_update_per_round=strategy_ocspa.aoi_update_per_round,
            selected_states_per_round=strategy_ocspa.selected_states_per_round,
            aggregate_states_per_round=strategy_ocspa.aggregate_states_per_round,
            save_dir=ocspa_run_dir,
            eta_max=eta_max,
            tau_max=tau_max,
            suffix="ocspa"
        )
    
    # OCSPA客户端异构性统计
    if hasattr(strategy_ocspa, "client_latency_log"):
        print_hetero_stats(strategy_ocspa.client_latency_log, strategy_name="OCSPA")

    # ====================== 第二步：执行FedAvg同步策略 ======================
    print("\n" + "="*60)
    print("开始执行FedAvg同步联邦学习策略")
    print("="*60)
    fedavg_run_dir = Path("sync_fl_results_fedavg")
    fedavg_run_dir.mkdir(exist_ok=True)

    # 新增：从配置读取FedAvg专属参数
    fraction_fit = context.run_config.get("fraction_fit", 0.2)  # 读取训练比例
    min_fit_clients = context.run_config.get("min_fit_clients", 4)  # 最小训练客户端数
    # 初始化FedAvg策略
    global_model_fedavg = Net()
    arrays_fedavg = ArrayRecord(global_model_fedavg.state_dict())
    
    strategy_fedavg = SyncFedAvg(
        lr=unified_lr,
        lr_decay=agg_lr_decay,
        num_supernodes=num_supernodes,
        fraction_fit=fraction_fit,  # 传递从配置读取的训练比例
        min_fit_clients=min_fit_clients,  # 传递最小训练客户端数
        cost_calibrate_xi=cost_calibrate_xi,  # 传递成本校准系数（与OCSPA一致）
        cost_weight_alpha=cost_weight_alpha  # 新增：传递服务器代价权重α
    )
    strategy_fedavg.set_save_path_and_run_dir(fedavg_run_dir, str(fedavg_run_dir))

    # 启动FedAvg训练（使用FedAvg专属评估函数）
    result_fedavg = strategy_fedavg.start(
        grid=grid,
        initial_arrays=arrays_fedavg,
        train_config=ConfigRecord({
            # 保持与OCSPA完全相同的客户端配置，确保实验公平性
            "lr": unified_lr,
            "alpha": alpha,
            "model_param_size": context.run_config["model_param_size"],
            "fpo_per_minibatch": context.run_config["fpo_per_minibatch"],
            "downlink_bandwidth": context.run_config["downlink_bandwidth"],
            "downlink_snr": context.run_config["downlink_snr"],
            "compute_jitter_factor": context.run_config["compute_jitter_factor"],
            "compute_lognorm_mean": context.run_config["compute_lognorm_mean"],
            "compute_lognorm_sigma": context.run_config["compute_lognorm_sigma"],
            "min_flops": context.run_config["min_flops"],
            "max_flops": context.run_config["max_flops"],
            "uplink_bandwidth_min": context.run_config["uplink_bandwidth_min"],
            "uplink_bandwidth_max": context.run_config["uplink_bandwidth_max"],
            "uplink_snr_min": context.run_config["uplink_snr_min"],
            "uplink_snr_max": context.run_config["uplink_snr_max"],
            "local-epochs": context.run_config["local-epochs"],
            "batch-size": context.run_config["batch-size"]
        }),
        num_rounds=num_rounds,
        evaluate_fn=lambda r, a: global_evaluate_fedavg(r, a),  # 绑定FedAvg指标
    )

    # 保存FedAvg最终模型
    torch.save(result_fedavg.arrays.to_torch_state_dict(), fedavg_run_dir / "final_model_fedavg.pt")
    
    # FedAvg基础可视化（无AOI/虚拟队列）
    plot_metrics(rounds_fedavg, global_accuracies_fedavg, global_losses_fedavg, 
                alpha, fedavg_run_dir, strategy_name="FedAvg（同步）", suffix="fedavg")
    plot_latency_metrics(getattr(strategy_fedavg, "round_latency_stats", {}), fedavg_run_dir, 
                        strategy_fedavg, strategy_name="FedAvg（同步）", suffix="fedavg")
    
    # FedAvg客户端异构性统计
    if hasattr(strategy_fedavg, "client_latency_log"):
        print_hetero_stats(strategy_fedavg.client_latency_log, strategy_name="FedAvg")

    # ====================== 第三步：生成双策略对比图 ======================
    print("\n" + "="*60)
    print("生成双策略对比可视化图表")
    print("="*60)
    # 基础性能对比
    plot_comparison_metrics(
        rounds_ocspa, global_accuracies_ocspa, global_losses_ocspa,
        rounds_fedavg, global_accuracies_fedavg, global_losses_fedavg,
        alpha, total_compare_dir
    )
    # 时延对比
    plot_comparison_latency(
        getattr(strategy_ocspa, "round_latency_stats", {}),
        getattr(strategy_fedavg, "round_latency_stats", {}),
        total_compare_dir
    )
    # 总定价对比（核心补充）
    plot_comparison_total_price(
        ocspa_total_price=getattr(strategy_ocspa, "round_total_price_ocspa", {}),
        fedavg_total_price=getattr(strategy_fedavg, "round_total_price", {}),
        save_dir=total_compare_dir,
        alpha=alpha
    )
    # 新增：服务器代价对比（核心新增）
    plot_comparison_server_cost(
        fedavg_server_cost=getattr(strategy_fedavg, "round_server_cost_fedavg", {}),
        ocspa_server_cost=getattr(strategy_ocspa, "round_server_cost_ocspa", {}),
        cost_weight_alpha=cost_weight_alpha,
        save_dir=total_compare_dir
    )

    print("\n✅ 双策略训练与对比完成！结果目录：")
    print(f"- OCSPA结果：{ocspa_run_dir.absolute()}")
    print(f"- FedAvg结果：{fedavg_run_dir.absolute()}")
    print(f"- 对比图表：{total_compare_dir.absolute()}")


def global_evaluate_ocspa(server_round: int, arrays: ArrayRecord) -> MetricRecord:
    """OCSPA专属全局评估函数（绑定OCSPA指标列表）"""
    model = Net()
    model.load_state_dict(arrays.to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    test_dataloader = load_centralized_dataset()
    test_loss, test_acc = test(model, test_dataloader, device)

    rounds_ocspa.append(server_round)
    global_accuracies_ocspa.append(test_acc)
    global_losses_ocspa.append(test_loss)

    print(f"OCSPA第{server_round}轮评估：准确率={test_acc:.4f}, 损失={test_loss:.4f}")
    return MetricRecord({"accuracy": test_acc, "loss": test_loss})


def global_evaluate_fedavg(server_round: int, arrays: ArrayRecord) -> MetricRecord:
    """FedAvg专属全局评估函数（绑定FedAvg指标列表）"""
    model = Net()
    model.load_state_dict(arrays.to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    test_dataloader = load_centralized_dataset()
    test_loss, test_acc = test(model, test_dataloader, device)

    rounds_fedavg.append(server_round)
    global_accuracies_fedavg.append(test_acc)
    global_losses_fedavg.append(test_loss)

    print(f"FedAvg第{server_round}轮评估：准确率={test_acc:.4f}, 损失={test_loss:.4f}")
    return MetricRecord({"accuracy": test_acc, "loss": test_loss})


def calculate_cumulative_latency(latency_stats: dict, key: str = "compute_aggregate_latency") -> Tuple[list, list]:
    """
    计算公式化时延的累计值
    :param latency_stats: 轮次时延统计字典
    :param key: 公式化时延字段名（OCSPA用"aggregate_latency"，FedAvg用"compute_aggregate_latency"）
    :return: 轮次列表、累计时延列表
    """
    rounds = sorted(latency_stats.keys())
    cumulative = []
    current_sum = 0.0
    for r in rounds:
        # 读取公式化单轮时延（确保非0）
        single_latency = latency_stats[r].get(key, latency_stats[r].get("max_client_latency", 0.0))
        current_sum += single_latency
        cumulative.append(current_sum)
    return rounds, cumulative


def plot_metrics(rounds, accuracies, losses, alpha: float, save_dir: Path, 
                strategy_name: str = "策略", suffix: str = "default") -> None:
    """通用化性能指标可视化（适配所有策略）"""
    plt.rcParams["font.family"] = ["SimHei", "SimSun"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(rounds, accuracies, marker='o', color='blue', label=f'{strategy_name}准确率')
    plt.title(f'{strategy_name}全局准确率 (alpha={alpha})')
    plt.xlabel('训练轮次')
    plt.ylabel('准确率')
    plt.grid(linestyle='--', alpha=0.7)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(rounds, losses, marker='s', color='red', label=f'{strategy_name}损失')
    plt.title(f'{strategy_name}全局损失 (alpha={alpha})')
    plt.xlabel('训练轮次')
    plt.ylabel('损失值')
    plt.grid(linestyle='--', alpha=0.7)
    plt.legend()

    plt.tight_layout()
    save_path = save_dir / f'fl_metrics_alpha_{alpha}_{suffix}.png'
    plt.savefig(save_path, dpi=300)
    print(f"{strategy_name}性能可视化已保存：{save_path}")
    plt.close()


def plot_latency_metrics(round_latency_stats: dict, save_dir: Path, strategy, 
                        strategy_name: str = "策略", suffix: str = "default") -> None:
    """通用化时延可视化（适配所有策略）"""
    plt.rcParams["font.family"] = ["SimHei", "SimSun"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.figure(figsize=(15, 6))

    # 轮次聚合时延
    plt.subplot(1, 2, 1)
    valid_rounds = [r for r in round_latency_stats if round_latency_stats[r].get("aggregate_latency", 0) > 0 or round_latency_stats[r].get("compute_aggregate_latency", 0) > 0]
    valid_rounds.sort()
    latencies = []
    for r in valid_rounds:
        latency = round_latency_stats[r].get("aggregate_latency", round_latency_stats[r].get("compute_aggregate_latency", 0))
        latencies.append(latency)
    
    plt.plot(valid_rounds, latencies, marker='^', color='green', linewidth=2, 
             label=f'{strategy_name}轮次聚合时延')
    plt.title(f'{strategy_name}轮次聚合时延变化')
    plt.xlabel('训练轮次')
    plt.ylabel('时延（秒）')
    plt.grid(linestyle='--', alpha=0.7)
    plt.legend()

    # 客户端通信时延分布
    plt.subplot(1, 2, 2)
    if hasattr(strategy, "client_latency_log"):
        comm_latencies = [
            entry["comm_latency"] 
            for entry in strategy.client_latency_log 
            if "comm_latency" in entry
        ]
        if comm_latencies:
            plt.hist(comm_latencies, bins=10, color='orange', alpha=0.7, edgecolor='black')
            plt.title(f'{strategy_name}客户端通信时延分布')
            plt.xlabel('通信时延（秒）')
            plt.ylabel('客户端数量')
            plt.grid(linestyle='--', alpha=0.7, axis='y')

    plt.tight_layout()
    save_path = save_dir / f'latency_metrics_{suffix}.png'
    plt.savefig(save_path, dpi=300)
    print(f"{strategy_name}时延可视化已保存：{save_path}")
    plt.close()


def plot_aoi_metrics(aoi_client_per_round: list, aoi_update_per_round: list, 
                    save_dir: Path, suffix: str = "default") -> None:
    """OCSPA特有：AOI指标可视化（保留原逻辑）"""
    plt.rcParams["font.family"] = ["SimHei", "SimSun"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.figure(figsize=(10, 6))

    rounds = [r["round"] for r in aoi_client_per_round]
    aoi_client_avg = [np.mean(list(r["aoi_client"].values())) for r in aoi_client_per_round]
    aoi_update_avg = [np.mean(list(r["aoi_update"].values())) for r in aoi_update_per_round]

    plt.plot(rounds, aoi_client_avg, marker='o', color='blue', label='AOI_of_client（平均值）')
    plt.plot(rounds, aoi_update_avg, marker='s', color='green', label='AOI_of_update（平均值）')
    plt.title('OCSPA算法 - 所有客户端AOI指标平均值演变')
    plt.xlabel('训练轮次')
    plt.ylabel('AOI平均值')
    plt.grid(linestyle='--', alpha=0.7)
    plt.legend()

    save_path = save_dir / f'aoi_metrics_{suffix}.png'
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"OCSPA AOI可视化已保存：{save_path}")
    plt.close()


def plot_virtual_queues(fairness_queue_per_round: list, staleness_queue_per_round: list, 
                       save_dir: Path, eta_max: float, tau_max: float, suffix: str = "default") -> None:
    """OCSPA特有：虚拟队列可视化（保留原逻辑）"""
    plt.rcParams["font.family"] = ["SimHei", "SimSun"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.figure(figsize=(12, 6))

    rounds = [r["round"] for r in fairness_queue_per_round]
    h_avg = [np.mean(list(r["fairness_queue"].values())) for r in fairness_queue_per_round]
    q_avg = [np.mean(list(r["staleness_queue"].values())) for r in staleness_queue_per_round]

    plt.subplot(1, 2, 1)
    plt.plot(rounds, h_avg, marker='o', color='red', label=f'H队列（η_max={eta_max}）')
    plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    plt.title('OCSPA算法 - 公平性队列H平均值演变')
    plt.xlabel('训练轮次')
    plt.ylabel('H平均值')
    plt.grid(linestyle='--', alpha=0.7)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(rounds, q_avg, marker='s', color='purple', label=f'Q队列（τ_max={tau_max}）')
    plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    plt.title('OCSPA算法 - 陈旧队列Q平均值演变')
    plt.xlabel('训练轮次')
    plt.ylabel('Q平均值')
    plt.grid(linestyle='--', alpha=0.7)
    plt.legend()

    save_path = save_dir / f'virtual_queues_{suffix}.png'
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"OCSPA虚拟队列可视化已保存：{save_path}")
    plt.close()


def plot_typical_client_aoi_timeline(
    aoi_client_per_round: list,
    aoi_update_per_round: list,
    selected_states_per_round: list,
    aggregate_states_per_round: list,
    save_dir: Path,
    eta_max: float,
    tau_max: float,
    num_typical_clients: int = 3,
    suffix: str = "default"
) -> None:
    """OCSPA特有：典型客户端AOI时间线（保留原逻辑）"""
    plt.rcParams["font.family"] = ["SimHei", "SimSun", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.figure(figsize=(14, 8))

    all_client_ids = set()
    for record in aoi_client_per_round:
        all_client_ids.update(record["aoi_client"].keys())
    all_client_ids = list(all_client_ids)
    if not all_client_ids:
        log(INFO, "【OCSPA】无客户端数据，跳过AOI时间线绘制")
        return

    client_data = {}
    for cid in all_client_ids:
        client_data[cid] = {
            "rounds": [],
            "aoi_client": [],
            "aoi_update": [],
            "selected_rounds": [],
            "aggregated_rounds": []
        }

    for round_idx in range(len(aoi_client_per_round)):
        aoi_client_rec = aoi_client_per_round[round_idx]
        aoi_update_rec = aoi_update_per_round[round_idx]
        select_rec = selected_states_per_round[round_idx]
        agg_rec = aggregate_states_per_round[round_idx]
        current_round = aoi_client_rec["round"]

        for cid in all_client_ids:
            client = client_data[cid]
            if current_round not in client["rounds"]:
                client["rounds"].append(current_round)
                
                aoi_client_val = aoi_client_rec["aoi_client"].get(cid, client["aoi_client"][-1] + 1 if client["aoi_client"] else 0)
                client["aoi_client"].append(aoi_client_val)
                
                aoi_update_val = aoi_update_rec["aoi_update"].get(cid, client["aoi_update"][-1] + 1 if client["aoi_update"] else 0)
                client["aoi_update"].append(aoi_update_val)

                if select_rec["selected_states"].get(cid, 0) == 1:
                    client["selected_rounds"].append(current_round)
                if agg_rec["aggregate_states"].get(cid, 0) == 1:
                    client["aggregated_rounds"].append(current_round)

    client_select_freq = {}
    total_rounds = len(aoi_client_per_round)
    for cid in all_client_ids:
        select_count = len(client_data[cid]["selected_rounds"])
        client_select_freq[cid] = select_count / total_rounds if total_rounds > 0 else 0

    sorted_clients = sorted(all_client_ids, key=lambda x: client_select_freq[x])
    typical_clients = sorted_clients[:num_typical_clients]

    colors = ['#2E86AB', '#A23B72', '#F18F01']
    markers = ['o', 's', '^']

    for idx, cid in enumerate(typical_clients):
        client = client_data[cid]
        plt.plot(client["rounds"], client["aoi_client"], 
                color=colors[idx], marker=markers[idx], 
                linestyle='-', linewidth=2, markersize=6,
                label=f'客户端{cid} - AOI_of_client')
        plt.plot(client["rounds"], client["aoi_update"], 
                color=colors[idx], marker=markers[idx], 
                linestyle='--', linewidth=2, markersize=6,
                label=f'客户端{cid} - AOI_of_update')

        select_rounds = client["selected_rounds"]
        agg_rounds = client["aggregated_rounds"]
        select_aoi = [client["aoi_client"][client["rounds"].index(r)] for r in select_rounds]
        agg_aoi = [client["aoi_update"][client["rounds"].index(r)] for r in agg_rounds]

        plt.scatter(select_rounds, select_aoi, color=colors[idx], s=100, 
                   marker='*', edgecolors='black', linewidth=1.5,
                   label=f'客户端{cid} - 选择时刻' if idx == 0 else "")
        plt.scatter(agg_rounds, agg_aoi, color=colors[idx], s=100, 
                   marker='D', edgecolors='black', linewidth=1.5,
                   label=f'客户端{cid} - 聚合时刻' if idx == 0 else "")

    plt.axhline(y=eta_max, color='red', linestyle=':', linewidth=2, alpha=0.7,
               label=f'η_max={eta_max}（公平性约束）')
    plt.axhline(y=tau_max, color='darkgreen', linestyle=':', linewidth=2, alpha=0.7,
               label=f'τ_max={tau_max}（陈旧性约束）')

    plt.title('OCSPA算法 - 典型客户端AOI指标时间线', fontsize=14, pad=20)
    plt.xlabel('训练轮次', fontsize=12)
    plt.ylabel('AOI值', fontsize=12)
    plt.grid(linestyle='--', alpha=0.7)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    plt.tight_layout()

    save_path = save_dir / f'typical_client_aoi_timeline_{suffix}.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"OCSPA典型客户端AOI时间线已保存：{save_path}")
    plt.close()


def print_hetero_stats(client_latency_log: list, strategy_name: str = "策略") -> None:
    """通用化客户端异构性统计"""
    all_flops = [
        entry.get("client_flops", 0) 
        for entry in client_latency_log 
        if "client_flops" in entry
    ]
    all_comm_latency = [
        entry["comm_latency"] 
        for entry in client_latency_log 
        if "comm_latency" in entry
    ]
    all_compute_latency = [
        entry["compute_latency"] 
        for entry in client_latency_log 
        if "compute_latency" in entry
    ]
    
    if all_flops and all_comm_latency and all_compute_latency:
        print(f"\n===== {strategy_name} 客户端异构性统计 =====")
        print("\n【算力分布】")
        print(f"客户端数量：{len(all_flops)}")
        print(f"最小算力：{min(all_flops):.1f} GFLOPs")
        print(f"最大算力：{max(all_flops):.1f} GFLOPs")
        print(f"平均算力：{np.mean(all_flops):.1f} GFLOPs")
        print(f"算力标准差：{np.std(all_flops):.1f}")
        
        print("\n【通信时延分布】")
        print(f"最小通信时延：{min(all_comm_latency):.4f} 秒")
        print(f"最大通信时延：{max(all_comm_latency):.4f} 秒")
        print(f"平均通信时延：{np.mean(all_comm_latency):.4f} 秒")
        print(f"通信时延标准差：{np.std(all_comm_latency):.4f}")
        
        print("\n【计算时延分布】")
        print(f"最小计算时延：{min(all_compute_latency):.4f} 秒")
        print(f"最大计算时延：{max(all_compute_latency):.4f} 秒")
        print(f"平均计算时延：{np.mean(all_compute_latency):.4f} 秒")
        print(f"计算时延标准差：{np.std(all_compute_latency):.4f}")


def plot_comparison_metrics(
    rounds_ocspa, acc_ocspa, loss_ocspa,
    rounds_fedavg, acc_fedavg, loss_fedavg,
    alpha: float, save_dir: Path
) -> None:
    """双策略准确率/损失对比图"""
    plt.rcParams["font.family"] = ["SimHei", "SimSun"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.figure(figsize=(14, 6))

    # 准确率对比
    plt.subplot(1, 2, 1)
    plt.plot(rounds_ocspa, acc_ocspa, marker='o', color='#2E86AB', linewidth=2, 
             label='OCSPA（异步）', markersize=6)
    plt.plot(rounds_fedavg, acc_fedavg, marker='s', color='#F18F01', linewidth=2, 
             label='FedAvg（同步）', markersize=6)
    plt.title(f'双策略全局准确率对比 (alpha={alpha})', fontsize=12)
    plt.xlabel('训练轮次')
    plt.ylabel('准确率')
    plt.grid(linestyle='--', alpha=0.7)
    plt.legend(fontsize=10)

    # 损失对比
    plt.subplot(1, 2, 2)
    plt.plot(rounds_ocspa, loss_ocspa, marker='o', color='#2E86AB', linewidth=2, 
             label='OCSPA（异步）', markersize=6)
    plt.plot(rounds_fedavg, loss_fedavg, marker='s', color='#F18F01', linewidth=2, 
             label='FedAvg（同步）', markersize=6)
    plt.title(f'双策略全局损失对比 (alpha={alpha})', fontsize=12)
    plt.xlabel('训练轮次')
    plt.ylabel('损失值')
    plt.grid(linestyle='--', alpha=0.7)
    plt.legend(fontsize=10)

    plt.tight_layout()
    save_path = save_dir / f'comparison_accuracy_loss_alpha_{alpha}.png'
    plt.savefig(save_path, dpi=300)
    print(f"双策略准确率/损失对比图已保存：{save_path}")
    plt.close()


def plot_comparison_latency(ocspa_latency_stats: dict, fedavg_latency_stats: dict, save_dir: Path) -> None:
    """双策略公式化累计时延对比图"""
    plt.rcParams["font.family"] = ["SimHei", "SimSun"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.figure(figsize=(12, 6))

    # OCSPA：公式化时延累计值
    ocspa_rounds, ocspa_cumulative = calculate_cumulative_latency(ocspa_latency_stats, key="aggregate_latency")
    # FedAvg：公式化时延累计值
    fedavg_rounds, fedavg_cumulative = calculate_cumulative_latency(fedavg_latency_stats, key="compute_aggregate_latency")

    # 绘图
    plt.plot(ocspa_rounds, ocspa_cumulative, marker='^', color='#2E86AB', linewidth=2, 
             label='OCSPA（异步）累计计算时延', markersize=6)
    plt.plot(fedavg_rounds, fedavg_cumulative, marker='v', color='#F18F01', linewidth=2, 
             label='FedAvg（同步）累计计算时延', markersize=6)
    
    plt.title('双策略公式化累计时延对比', fontsize=12)
    plt.xlabel('训练轮次')
    plt.ylabel('累计计算时延（秒）')
    plt.grid(linestyle='--', alpha=0.7)
    plt.legend(fontsize=10)

    plt.tight_layout()
    save_path = save_dir / 'comparison_cumulative_compute_latency.png'
    plt.savefig(save_path, dpi=300)
    print(f"双策略公式化累计时延对比图已保存：{save_path}")
    plt.close()


def plot_comparison_total_price(
    ocspa_total_price: Dict[int, float],
    fedavg_total_price: Dict[int, float],
    save_dir: Path,
    alpha: float
) -> None:
    """双策略每轮总定价对比图（核心新增）"""
    plt.rcParams["font.family"] = ["SimHei", "SimSun"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.figure(figsize=(12, 6))

    # 数据处理：轮次对齐，填充缺失值为0
    all_rounds = sorted(set(ocspa_total_price.keys()).union(set(fedavg_total_price.keys())))
    ocspa_prices = [ocspa_total_price.get(r, 0.0) for r in all_rounds]
    fedavg_prices = [fedavg_total_price.get(r, 0.0) for r in all_rounds]

    # 绘图
    plt.plot(all_rounds, ocspa_prices, marker='o', color='#2E86AB', linewidth=2.5, 
             label='OCSPA（异步）：选中客户端定价求和', markersize=7)
    plt.plot(all_rounds, fedavg_prices, marker='s', color='#F18F01', linewidth=2.5, 
             label='FedAvg（同步）：统一定价×选中数量', markersize=7)

    # 图表配置
    plt.title(f'双策略每轮总定价对比 (alpha={alpha})', fontsize=14, pad=20)
    plt.xlabel('训练轮次', fontsize=12)
    plt.ylabel('总定价', fontsize=12)
    plt.grid(linestyle='--', alpha=0.7)
    plt.legend(fontsize=11, loc='upper right')

    # 统计信息标注
    ocspa_total_sum = sum(ocspa_prices)
    fedavg_total_sum = sum(fedavg_prices)
    plt.annotate(
        f'OCSPA累计总定价：{ocspa_total_sum:.2f}\nFedAvg累计总定价：{fedavg_total_sum:.2f}',
        xy=(0.02, 0.98), xycoords='axes fraction',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
        verticalalignment='top', fontsize=10
    )

    plt.tight_layout()
    save_path = save_dir / f'comparison_total_price_alpha_{alpha}.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"双策略总定价对比图已保存：{save_path}")
    plt.close()

    # 保存总定价统计数据
    price_stats = {
        "ocspa_round_total_price": ocspa_total_price,
        "fedavg_round_total_price": fedavg_total_price,
        "ocspa_cumulative_total": ocspa_total_sum,
        "fedavg_cumulative_total": fedavg_total_sum,
        "alpha": alpha
    }
    stats_path = save_dir / f'total_price_comparison_stats_alpha_{alpha}.json'
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(price_stats, f, indent=2, ensure_ascii=False)
    print(f"双策略总定价统计数据已保存：{stats_path}")


def plot_comparison_server_cost(
    fedavg_server_cost: Dict[int, float],
    ocspa_server_cost: Dict[int, float],
    cost_weight_alpha: float,
    save_dir: str = "fl_comparison_results"
) -> None:
    """
    新增：绘制双策略服务器代价随轮次变化对比图
    :param fedavg_server_cost: FedAvg每轮服务器代价 {轮次: 代价}
    :param ocspa_server_cost: OCSPA每轮服务器代价 {轮次: 代价}
    :param cost_weight_alpha: 成本权重α
    :param save_dir: 保存目录
    """
    try:
        plt.rcParams["font.family"] = ["SimHei", "SimSun"]  # 支持中文
        plt.rcParams["axes.unicode_minus"] = False
        
        # 创建保存目录
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        # 轮次对齐
        all_rounds = sorted(set(list(fedavg_server_cost.keys()) + list(ocspa_server_cost.keys())))
        fedavg_values = [fedavg_server_cost.get(round_num, 0.0) for round_num in all_rounds]
        ocspa_values = [ocspa_server_cost.get(round_num, 0.0) for round_num in all_rounds]
        
        # 绘图
        plt.figure(figsize=(12, 6))
        plt.plot(all_rounds, fedavg_values, marker='o', color='#F18F01', 
                 label='FedAvg（同步）', linewidth=2.5, markersize=7)
        plt.plot(all_rounds, ocspa_values, marker='s', color='#2E86AB', 
                 label='OCSPA（异步）', linewidth=2.5, markersize=7)
        
        # 图表配置
        plt.title(f'双策略服务器代价对比 (α={cost_weight_alpha})', fontsize=14, fontweight='bold', pad=20)
        plt.xlabel('训练轮次', fontsize=12)
        plt.ylabel('服务器代价', fontsize=12)
        plt.legend(fontsize=11, loc='upper right')
        plt.grid(True, alpha=0.3, linestyle='--')
        
        # 统计信息标注
        fedavg_total_cost = sum(fedavg_values)
        ocspa_total_cost = sum(ocspa_values)
        plt.annotate(
            f'FedAvg累计代价：{fedavg_total_cost:.4f}\nOCSPA累计代价：{ocspa_total_cost:.4f}\nα={cost_weight_alpha}',
            xy=(0.02, 0.98), xycoords='axes fraction',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
            verticalalignment='top', fontsize=10
        )
        
        # 保存图片
        save_path = f"{save_dir}/comparison_server_cost_alpha_{cost_weight_alpha}.png"
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        # 保存服务器代价统计数据
        cost_stats = {
            "cost_weight_alpha": cost_weight_alpha,
            "fedavg_round_server_cost": fedavg_server_cost,
            "ocspa_round_server_cost": ocspa_server_cost,
            "fedavg_total_server_cost": fedavg_total_cost,
            "ocspa_total_server_cost": ocspa_total_cost,
            "all_rounds": all_rounds
        }
        stats_path = save_dir / f'server_cost_comparison_stats_alpha_{cost_weight_alpha}.json'
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump(cost_stats, f, indent=2, ensure_ascii=False)
        
        log(INFO, f"服务器代价对比图已保存至: {save_path}")
        log(INFO, f"服务器代价统计数据已保存至: {stats_path}")
        
    except ImportError:
        log(INFO, "【可视化】缺少matplotlib库，无法绘制服务器代价对比图，请安装: pip install matplotlib")
    except Exception as e:
        log(INFO, f"【可视化】绘制服务器代价对比图失败: {str(e)}")