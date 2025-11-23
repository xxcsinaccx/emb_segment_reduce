import subprocess
commands = [
    "make",
    "HIP_VISIBLE_DEVICES=7 ./applications_emb_segment_reduce_fwd",
]
workdir = "/emb_segment_reduce/forward"
for cmd in commands:
    print(f"running: {cmd}")
    result = subprocess.run(cmd, shell=True, cwd=workdir)
    if result.returncode != 0:
        print(f"fail: {cmd}")
        break
