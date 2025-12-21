import mujoco
import mujoco.viewer
import time

# 加载你的 XML
model = mujoco.MjModel.from_xml_path("dog.xml")
data = mujoco.MjData(model)

# 启动查看器
print("🍎 牛顿苹果测试：如果 XML 没问题，狗应该会掉下来！")
with mujoco.viewer.launch_passive(model, data) as viewer:
    # 让时间走 1000 步
    for _ in range(1000):
        # 纯物理计算，不给电机任何指令
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(0.005)
