import torch

from distill.mock_env import MockNavEnv
from eval.harness import StudentPolicy, TeacherPolicy, run_episodes, wilson
from students.models import build_student
from teacher.ntnu_teacher import NTNUTeacher


def test_wilson():
    p, lo, hi = wilson(95, 100)
    assert abs(p - 0.95) < 1e-9 and 0.88 < lo < 0.9 and 0.97 < hi < 0.99


def test_run_exact_number_of_episodes():
    env = MockNavEnv(num_envs=8, episode_len=12, seed=0)
    torch.manual_seed(0)
    res = run_episodes(env, TeacherPolicy(NTNUTeacher()), 20, torch.device("cpu"))
    assert res["episodes"] == 20
    assert abs(res["success"] + res["crash"] + res["timeout"] - 1.0) < 1e-9
    res2 = run_episodes(MockNavEnv(num_envs=4, episode_len=12, seed=0),
                        StudentPolicy(build_student({"family": "nogrid_cnn"})), 7, torch.device("cpu"))
    assert res2["episodes"] == 7
