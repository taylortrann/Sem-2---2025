import math
import random


class MinHeap:
    def __init__(self):
        self.a = []

    def __len__(self):
        return len(self.a)

    def push(self, x):
        a = self.a
        a.append(x)
        i = len(self.a) - 1

        xi = x
        while i > 0:
            p = (i - 1) // 2
            if a[p] <= x:
                break
            a[i] = a[p]
            i = p
        a[i] = xi

    def pop(self):
        a = self.a
        if not a:
            raise IndexError('pop from empty heap')
        root = a[0]
        last = a.pop()
        if a:
            i = 0
            n = len(a)
            x = last
            while True:
                l = 2 * i + 1
                if l >= n:
                    break
                r = l + 1
                best = l
                if r < n and a[r] < a[l]:
                    best = r
                if a[best] < x:
                    a[i] = a[best]
                    i = best
                else:
                    break
            a[i] = x
        return root


# ---------------------------
# DES: single queue, c servers
# ---------------------------

ARRIVAL = 1
DEPARTURE = 2

def exp_rv(lmbda):
    # exponential with rate lambda
    # U~(0,1):  X = -ln(1-U)/lambda
    u = random.random()
    return -math.log1p(-u) / lmbda

def simulate_mm_c(
        arrival_rate,
        service_rate,
        servers = 2,
        sim_time = 10000.0,
        seed = 42
):
    random.seed(seed)

    # State
    t = 0.0
    servers_busy = 0
    queue = []              # Store arrival time only (FIFO)
    evq = MinHeap()         # event queue: (event_time, event_type, payload)

    # Metrics accumulators
    served = 0
    wait_times = []
    system_times = []

    # Time-average queue length (Lq) via area under curve
    area_q = 0.0
    last_t = 0.0

    # Server utilization (total busy time across all servers)
    # Track area of servers_busy over time → divide by (c * T)
    area_busy = 0.0

    # Schedule first arrival
    evq.push((0.0 + exp_rv(arrival_rate), ARRIVAL, None))

    while len(evq) > 0:
        et, etype, payload = evq.pop()
        if et > sim_time:
            # stop at sim_time; no more event handling beyond horizon
            break

        # Integrate areas since last event
        dt = et - last_t
        if dt < 0:
            # numerical guard, shouldn't happen
            dt = 0.0
        area_q += len(queue) * dt
        area_busy += servers_busy * dt
        t = et
        last_t = et

        if etype == ARRIVAL:
            # ARRIVAL logic
            # next arrival
            next_arr = t + exp_rv(arrival_rate)
            if next_arr <= sim_time:
                evq.push((next_arr, ARRIVAL, None))

            if servers_busy < servers:
                # start service immediately
                servers_busy += 1
                service_time = exp_rv(service_rate)
                # payload carries the customer's arrival time (for metrics)
                evq.push((t + service_time, DEPARTURE, t))  # arrival_time = t (no wait)
            else:
                # enqueue arrival time (for wait calc later)
                queue.append(t)
        else: #DEPARTURE
            served += 1
            arrival_time = payload # when this customer arrived to system
            if arrival_time is None:
                arrival_time = t # safety
            # For this customer, compute times
            # If they started service immediately, wait=0; else we set later.
            # At departure, the customer's wait time = start_service - arrival_time.
            # But we didn't carry start_service; workaround:
            # - If served immediately: arrival_time == service_start
            # - If from queue: we'll compute now when we start next.
            # So for the one who is leaving now, system time is t - arrival_time
            system_times.append(t - arrival_time)
            # (wait time for this one is unknown if they had queued?
            # Actually we can compute wait time for them at service start time, not departure.
            # For immediate service, wait=0 — handle then.)

            if queue:
                # next queued customer start service now
                arr2 = queue.pop()
                wait_times.append(t - arr2) # they start now; waited from  arr2 to t
                service_time = exp_rv(service_rate)
                evq.push((t + service_time, DEPARTURE, arr2)) # carry their arrival time
                # servers_busy stays the same (someone left, someone started)
            else:
                # No one waiting → a server becomes idle
                servers_busy -= 1

# Close any remaining area to sim_time (if last event < sim_time)
    if last_t < sim_time:
        dt = sim_time - last_t
        area_q += len(queue) * dt
        area_busy += servers_busy * dt

    T = sim_time
    c = servers

    # Metrics
    served_cnt = served
    throughput = served_cnt / T if T > 0 else 0.0
    avg_wait = (sum(wait_times) / len(wait_times)) if wait_times else 0.0
    p95_wait = percentile(wait_times, 95.0) if wait_times else 0.0
    avg_system = (sum(system_times) / len(system_times)) if system_times else 0.0
    Lq = area_q / T
    utilization = (area_busy / (c * T)) if T > 0 else 0.0

    return {
        "served": served_cnt,
        "avg_wait": avg_wait,
        "p95_wait": p95_wait,
        "avg_system_time": avg_system,
        "avg_queue_len": Lq,
        "throughput": throughput,
        "utilization": utilization,
        "params": {
            "lambda": arrival_rate,
            "mu": service_rate,
            "servers": servers,
            "sim_time": sim_time,
            "seed": seed,
        },
    }

def percentile(xs, p):
    if not xs:
        return 0.0
    xs = sorted(xs)
    k = (len(xs) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return xs[int(k)]
    return xs[f] + (xs[c] - xs[f]) * (k - f)

# ------------- Demo -------------
if __name__ == "__main__":
    # Ví dụ: M/M/c với λ=1.8, μ=1.0, c=2 (utilization ~= 0.9 per server if stable)
    res = simulate_mm_c(
        arrival_rate=1.8,
        service_rate=1.0,
        servers=2,
        sim_time=20000.0,
        seed=123
    )
    print("Params:", res["params"])
    print(f"Served           : {res['served']}")
    print(f"Avg wait (Wq)    : {res['avg_wait']:.4f}")
    print(f"P95 wait         : {res['p95_wait']:.4f}")
    print(f"Avg system time W: {res['avg_system_time']:.4f}")
    print(f"Avg queue length Lq: {res['avg_queue_len']:.4f}")
    print(f"Throughput (jobs/s): {res['throughput']:.4f}")
    print(f"Utilization (ρ)     : {res['utilization']:.4f}")







