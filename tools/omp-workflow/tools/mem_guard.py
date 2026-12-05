"""执行者开到 10 个后的内存保护：每 20 秒看一次。可用内存 <4G 或 zram 交换用掉 >80% 时，
把 flow.json 的 builders 降 2（最低 4），派工就不再开新的执行者（正在写的不打断）；
宽松下来（可用 >10G 且交换 <65%）持续 5 分钟，再升回去，最多到 10。最多跑 10 小时。"""
import json, os, re, time
FLOW = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "flow.json")
end = time.time() + 12 * 3600
easy_since = None


def meminfo():
    d = {}
    for ln in open("/proc/meminfo"):
        k, v = ln.split(":")
        d[k] = int(v.split()[0]) / 1048576  # GiB
    return d["MemAvailable"], (d["SwapTotal"] - d["SwapFree"]) / max(d["SwapTotal"], 1e-9)


def set_builders(n):
    s = open(FLOW, encoding="utf-8").read()
    cur = int(re.search(r'^ "builders": (\d+),', s, re.M)[1])
    if cur != n:
        open(FLOW, "w", encoding="utf-8").write(re.sub(r'^ "builders": \d+,', f' "builders": {n},', s, count=1, flags=re.M))
        json.load(open(FLOW, encoding="utf-8"))
        print(time.strftime("%H:%M:%S"), f"builders {cur} -> {n}", flush=True)
    return cur


while time.time() < end:
    avail, swap = meminfo()
    cur = int(re.search(r'^ "builders": (\d+),', open(FLOW, encoding="utf-8").read(), re.M)[1])
    if avail < 4 or swap > 0.80:
        easy_since = None
        if cur > 4:
            print(time.strftime("%H:%M:%S"), f"内存紧：可用 {avail:.1f}G，交换 {swap:.0%}", flush=True)
            set_builders(max(4, cur - 2))
    elif avail > 10 and swap < 0.65:
        easy_since = easy_since or time.time()
        if cur < 10 and time.time() - easy_since > 300:
            set_builders(min(10, cur + 2))
            easy_since = time.time()
    else:
        easy_since = None
    time.sleep(20)
