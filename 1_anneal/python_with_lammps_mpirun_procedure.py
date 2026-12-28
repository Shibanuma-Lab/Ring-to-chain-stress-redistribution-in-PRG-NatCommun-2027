"""
    - 该代码用于对聚合物体系进行退火操作。
    - 根据判定条件(density)来决定是否进入下一个stage。
    - slope of linear_fit

    - input value:

        1. history_length
        2. slope_tolerance
        3. check_interval
        4. consecutive_needed
        5. max_total_steps

    - 判定条件为：
        1. calculate the average_density in 'history_length' => M1
        2. calculate the average_density in the next 'history_length' => M2
        3. time_interval_ps = ('check_interval' * timestep_fs) / 1000.0
        4. slope_per_ps = (M2 - M1)/time_interval_ps
        5. if abs(slope_per_ps) < 'slope_tolerance' holds true for 'consecutive_needed'
        6. start the next stage.

    - log:
        1. 2025.02.07;
        2. 2025.02.12:
            增加了"max_total_steps"
        3. 2025.02.17:
            add variable to control the pressure easily
            add the 'name' of log.file
        4. 2025.04.02:
            增加了GPU加速

    - Date: 2025.04.02        
"""

from mpi4py import MPI
from lammps import lammps
import numpy as np
from collections import deque

# ========== 全局控制/默认配置部分 ==========
comm = MPI.COMM_WORLD
rank = comm.Get_rank()

# 1. 连续满足收敛条件的判据
consecutive_needed = 200

# 2. 默认阶段参数
DEFAULT_STAGE_SETTINGS = {
    "timestep": 0.5,          # fs
    "slope_tolerance": 1.0e-3,
    "history_length": 401,
}

# 3. 其他全局参数
check_interval = 50       # 每次 run 的步数
max_total_steps = 2000000  # 全局总步数上限

# 记录已经运行的总步数
total_steps_run = 0
# 记录累计时间(单位 ps)
time_so_far_ps = 0.0

# ========== 初始化 LAMMPS ==========
lmp = lammps(comm=comm)
if rank == 0:
    print("Initializing LAMMPS with GPU support...")

lmp.command("package gpu 1 neigh no")
lmp.command("suffix gpu")

lmp.command("units real")
lmp.command("atom_style full")
lmp.command("bond_style hybrid harmonic")
lmp.command("angle_style hybrid harmonic")
lmp.command("dihedral_style hybrid fourier")
lmp.command("improper_style hybrid cvff")
lmp.command("pair_style hybrid lj/charmm/coul/long 9.0 10.0 10.0")
lmp.command("kspace_style pppm 0.0001")
lmp.command("pair_modify mix arithmetic")
lmp.command("special_bonds amber")

# 读取数据文件
lmp.command("read_data prg_chains_100_separate_local_bend_new.data")
lmp.command("include system.in.settings")

lmp.command("variable Pmax equal 28000")
lmp.command("variable 001P equal 0.01*${Pmax}")
lmp.command("variable 01P equal 0.1*${Pmax}")
lmp.command("variable 05P equal 0.5*${Pmax}")

lmp.command("thermo 100")
lmp.command("thermo_style custom step time temp press pe ke etotal ebond")
lmp.command("minimize 0.0 0.0 1000 100000")

lmp.command("log anneal_ws1_0402_10chains.lammps")
lmp.command("thermo 50")
lmp.command("thermo_style custom step time temp press pe ke etotal ebond vol density")

lmp.command("reset_timestep 0")
lmp.command("velocity all create 300 32479 dist gaussian loop geom")

# ========== 阶段配置 ==========
stages = [
    {
        "step_name": "Step1",
        "fix_command": "fix 1 all npt temp 300.0 300.0 $(100.0*dt) iso 1.0 1.0 $(1000.0*dt)",
    },
    {
        "step_name": "Step2",
        "fix_command": "fix 1 all npt temp 1000.0 1000.0 $(100.0*dt) iso ${001P} ${001P} $(1000.0*dt)",
    },
    {
        "step_name": "Step3",
        "fix_command": "fix 1 all npt temp 1000.0 1000.0 $(100.0*dt) iso ${01P} ${01P} $(1000.0*dt)",
    },
    {
        "step_name": "Step4",
        "fix_command": "fix 1 all npt temp 1000.0 1000.0 $(100.0*dt) iso ${05P} ${05P} $(1000.0*dt)",
    },
    {
        "step_name": "Step5",
        "fix_command": "fix 1 all npt temp 1000.0 1000.0 $(100.0*dt) iso ${Pmax} ${Pmax} $(1000.0*dt)",
    },
    {
        "step_name": "Step6",
        "fix_command": "fix 1 all npt temp 300.0 300.0 $(100.0*dt) iso ${Pmax} ${Pmax} $(1000.0*dt)",
    },
    {
        "step_name": "Step7",
        "fix_command": "fix 1 all npt temp 300.0 300.0 $(100.0*dt) iso ${05P} ${05P} $(1000.0*dt)",
    },
    {
        "step_name": "Step8",
        "fix_command": "fix 1 all npt temp 300.0 300.0 $(100.0*dt) iso ${01P} ${01P} $(1000.0*dt)",
    },
    {
        "step_name": "Step9",
        "fix_command": "fix 1 all npt temp 300.0 300.0 $(100.0*dt) iso ${001P} ${001P} $(1000.0*dt)",
    },     
    {
        "step_name": "Step10",
        "fix_command": "fix 1 all npt temp 300.0 300.0 $(100.0*dt) iso 1.0 1.0 $(1000.0*dt)",
    }, 
]

# ========== 辅助函数: 对 (time, density) 做 polyfit(线性) ==========
def compute_slope_via_polyfit(data_pairs):
    """
    data_pairs: list of (time_ps, density)
    返回: slope (单位: density/ps)
    """
    if len(data_pairs) < 2:
        return 0.0
    x_vals = [item[0] for item in data_pairs]
    y_vals = [item[1] for item in data_pairs]
    slope, intercept = np.polyfit(x_vals, y_vals, 1)
    return slope

def monitor_and_run(lmp, stage):
    """
    在每次 run chunk 之后, 存储 (time_so_far_ps, density),
    当累积 >= history_length 个点时, 用 polyfit 得到斜率(单位: density/ps).
    若其绝对值 < slope_tolerance 连续满足 consecutive_needed 次, 则判定收敛.
    """
    global total_steps_run, max_total_steps
    global time_so_far_ps

    # 1) 取阶段参数(若没写，就用默认)
    step_name = stage["step_name"]
    fix_command = stage["fix_command"]
    timestep_fs = stage.get("timestep", DEFAULT_STAGE_SETTINGS["timestep"])
    slope_tolerance = stage.get("slope_tolerance", DEFAULT_STAGE_SETTINGS["slope_tolerance"])
    history_length = stage.get("history_length", DEFAULT_STAGE_SETTINGS["history_length"])

    # 2) 设置timestep + fix
    lmp.command(f"timestep {timestep_fs}")
    lmp.command(fix_command)
    if rank == 0:
        print(f"[{step_name}] fix={fix_command}, dt={timestep_fs} fs, slope_tol={slope_tolerance}")

    # 3) 用 deque 来储存 (time_ps, density)
    data_window = deque(maxlen=history_length)
    consecutive_satisfied = 0
    stabilized = False

    # 4) 进入循环, 每次 run check_interval
    while True:
        # 先判断剩余步数
        remain_steps = max_total_steps - total_steps_run
        if remain_steps <= 0:
            if rank == 0:
                print(f"[{step_name}] global step limit {max_total_steps} reached.")
            break

        chunk_run = min(check_interval, remain_steps)

        # run
        lmp.command(f"run {chunk_run} post no")
        total_steps_run += chunk_run

        # 更新累计时间
        # chunk_run * timestep_fs (单位 fs), 换成 ps => fs/1000
        time_so_far_ps += (chunk_run * timestep_fs) / 1000.0

        if rank == 0:
            print(f"[{step_name}] ran {chunk_run} steps, total_steps={total_steps_run}/{max_total_steps}, time_so_far={time_so_far_ps:.3f} ps")

        # 获取当前热力学量
        current_density = lmp.get_thermo("density")
        # 放进 data_window
        data_window.append( (time_so_far_ps, current_density) )
        if rank == 0:
            print(f"[{step_name}] density={current_density:.5f}")

        # 如果 data_window 满了, 做线性拟合
        if len(data_window) == history_length:
            slope_per_ps = compute_slope_via_polyfit(list(data_window))
            if rank == 0:
                print(f"[{step_name}] slope (polyfit) = {slope_per_ps:.5e}, tol={slope_tolerance}")

            if abs(slope_per_ps) < slope_tolerance:
                consecutive_satisfied += 1
                if rank == 0:
                    print(f"[{step_name}] slope OK {consecutive_satisfied}/{consecutive_needed}")
            else:
                consecutive_satisfied = 0

            if consecutive_satisfied >= consecutive_needed:
                if rank == 0:
                    print(f"[{step_name}] Density stabilized => consecutive {consecutive_satisfied}")
                stabilized = True
                break

        # 再次检查是否到达上限
        if total_steps_run >= max_total_steps:
            if rank == 0:
                print(f"[{step_name}] reach max steps => break")
            break

    # 结束本阶段
    lmp.command("unfix 1")
    lmp.command(f"write_data {step_name}-final.data")
    if rank == 0:
        if stabilized:
            print(f"[{step_name}] completed by slope polyfit stabilization.")
        else:
            print(f"[{step_name}] ended by step limit or forcibly break.")

def main_run():
    global total_steps_run
    for stage in stages:
        if rank == 0:
            print(f"\n===== Starting {stage['step_name']} =====\n")
        if total_steps_run >= max_total_steps:
            if rank == 0:
                print(f"Global step limit {max_total_steps} reached. Skip remaining stages.")
            break
        monitor_and_run(lmp, stage)

    if rank == 0:
        print("ALL DONE!")

if __name__ == "__main__":
    main_run()


