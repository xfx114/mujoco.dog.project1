import os
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# ================= 配置区 =================
# 填写你要读取的日志文件夹路径，比如 "./logs_sit/PPO_1"
# 你的文件夹里应该有类似 events.out.tfevents... 的文件
LOG_DIR = "./logs_sit/PPO_1"  # 注意替换成你实际的文件夹名字

# 你想画的曲线名称 (Stable Baselines3 默认的奖励曲线名字是 'rollout/ep_rew_mean')
SCALAR_TAG = 'rollout/ep_rew_mean' 
# ==========================================

def plot_tensorboard_log(log_dir, tag):
    print(f"🔍 正在解析日志: {log_dir}")
    
    # 初始化解析器
    event_acc = EventAccumulator(log_dir)
    event_acc.Reload()

    # 检查是否有我们要的数据
    if tag not in event_acc.Tags()['scalars']:
        print(f"❌ 找不到标签: '{tag}'")
        print("当前可用的标签有:", event_acc.Tags()['scalars'])
        return

    # 提取 step 和 value
    events = event_acc.Scalars(tag)
    steps = [e.step for e in events]
    rewards = [e.value for e in events]

    print(f"✅ 成功读取 {len(steps)} 条数据！正在绘制曲线...")

    # ==== 开始画图 (精美排版，适合放 PPT) ====
    plt.figure(figsize=(10, 6), dpi=150) # 设置高清画布
    plt.plot(steps, rewards, color='#22d3ee', linewidth=2.5, label='Episode Reward Mean')

    # 设置背景颜色和网格（科技风，适配你的 PPT）
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.gca().set_facecolor('#f8fafc')

    # 标题和标签
    task_name = log_dir.split('_')[1].split('/')[0].upper() # 自动提取任务名
    plt.title(f'Training Curve: {task_name} Task', fontsize=18, fontweight='bold', pad=15)
    plt.xlabel('Training Steps', fontsize=14)
    plt.ylabel('Reward', fontsize=14)
    
    # 调整坐标轴的数值格式 (例如把 1000000 变成 1M)
    formatter = plt.FuncFormatter(lambda x, pos: f"{int(x/1000)}k" if x >= 1000 else str(int(x)))
    plt.gca().xaxis.set_major_formatter(formatter)

    plt.legend(fontsize=12, loc='lower right')
    plt.tight_layout()

    # 保存图片并显示
    save_path = f"reward_curve_{task_name}.png"
    plt.savefig(save_path, bbox_inches='tight')
    print(f"📸 曲线图已保存为: {save_path} (可以直接拖进 PPT！)")
    
    plt.show()

if __name__ == "__main__":
    if not os.path.exists(LOG_DIR):
        print(f"⚠️ 找不到文件夹: {LOG_DIR}")
    else:
        plot_tensorboard_log(LOG_DIR, SCALAR_TAG)