import subprocess
commands = [
    "make",
    "HIP_VISIBLE_DEVICES=7 ./applications_emb_segment_reduce_bwd",
]
workdir = "/emb_segment_reduce/backward"
for cmd in commands:
    print(f"running: {cmd}")
    result = subprocess.run(cmd, shell=True, cwd=workdir)
    if result.returncode != 0:
        print(f"fail: {cmd}")
        break
