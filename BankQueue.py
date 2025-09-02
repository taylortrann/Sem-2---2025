import math
import random

ARRIVAL = 0
DEPARTURE = 1

class FIFOQueue:
    def __init__(self):
        self.head = None
        self.tail = None
        self.size = 0

    def __len__(self):
        return self.size

    def enqueue(self, value):
        x = Node(value)
        if self.head is None:
            self.head = x
            self.tail = x
        else:
            self.tail.next = x
            self.tail = x
        self.size += 1

    def dequeue(self):
        if self.head is None:
            raise IndexError("queue is empty")
        x = self.head.value
        self.head = self.head.next
        if self.head is None:
            self.tail = None
        self.size -= 1
        return x


    def peek(self):
        if self.head is None:
            raise IndexError("queue is empty")
        return self.head.value

class Node:
    def __init__(self, value):
        self.value = value
        self.next = None

class MinHeap:
    def __init__(self):
        self.a = []

    def sift_up(self, idx):
        while idx > 0:
            parent = (idx - 1) // 2
            if self.a[parent] > self.a[idx]:
                self.a[idx], self.a[parent] = self.a[parent], self.a[idx]
                idx = parent
            else:
                break

    def sift_down(self, idx):
        n = len(self.a)
        while True:
            left = 2 * idx + 1
            right = 2 * idx + 2
            smallest = idx
            if left < n and self.a[left] < self.a[smallest]:
                smallest = left
            if right < n and self.a[right] < self.a[smallest]:
                smallest = right

            if smallest != idx:
                self.a[idx], self.a[smallest] = self.a[smallest], self.a[idx]
                idx = smallest
            else:
                break
    def __len__(self):
        return len(self.a)

    def push(self, x):
        self.a.append(x)
        self.sift_up(len(self.a) - 1)

    def pop(self):
        if not self.a:
            raise IndexError("pop from empty list")
        if len(self.a) == 1:
            return self.a.pop()
        min_value = self.a[0]
        last = self.a.pop()
        self.a[0] = last
        self.sift_down(0)
        return min_value

    def peek(self):
        if not self.a:
            raise IndexError("peek from empty list")
        return self.a[0]

class Simulator:
    def __init__(self, n_servers):
        self.c = n_servers
        self.time = 0.0
        self.busy = 0
        self.events = MinHeap()
        self.queue = FIFOQueue()
        self.seq = 0
        self.next_cid = 0
        self.free = list(reversed(range(self.c)))
        self.arrival_source = None

        self.arrival_time = {}
        self.start_time = {}


        # metrics
        self.last_t = 0.0
        self.area_q = 0.0
        self.area_busy = 0.0
        self.completed = 0
        self.total_wait = 0.0
        self.total_respond = 0.0
        self.t0 = None # set after processing first event



    # Helper methods
    def next_seq(self):
        s = self.seq
        self.seq += 1
        return s

    def _next_cid(self):
        c = self.next_cid
        self.next_cid += 1
        return c

    def _acquire_server(self): # Helper to check if server is busy or not, then return the server
        if self.free:
            sid = self.free.pop()
            self.busy += 1
            return sid
        else:
            return None


    def _release_server(self, sid):
        self.busy -= 1
        self.free.append(sid)

    def _schedule_departure(self, at_time, sid, cid):
        seq = self.next_seq()
        event = (at_time, DEPARTURE, seq, sid, None, cid)
        self.events.push(event)

    def attach_arrival_source(self, fn):
        self.arrival_source = fn

    def seed_first_arrival(self, t_first, service_time, cid = None):
        if t_first < 0:
            raise ValueError('Arrival time must be positive')
        if service_time <= 0:
            raise ValueError('Service time must > 0')

        if cid is None:
            cid = self._next_cid()
        seq = self.next_seq()
        event = (t_first, ARRIVAL, seq, None, service_time, cid)        # (t, kind(ARR or DEP), seq, sid, s_time, cid)
        self.events.push(event)
        return event

    def peek_next_event_time(self):
        if len(self.events) == 0:
            return None
        return self.events.peek()[0] # return the first item in heap with value at 0 index which is time initiate

    def step(self):
        if len(self.events) == 0: return None

        e = self.events.pop()
        t, kind, seq, sid, s_time, cid = e #t = event time
        assert t >= self.time
        """
        update global time of sim system with the next event's time (sequentially, if next event is arrival, then self.time
        now will be the arrival time, otherwise, it will be the departure time
        """

        """ METRIC GATHERING"""
        self.time = t
        delta = t - self.last_t
        self.area_q += (len(self.queue)) * delta
        self.area_busy += self.busy * delta  # KHÔNG dùng len(self.busy)
        self.last_t = t
        if self.t0 is None:
            self.t0 = t


        if kind == ARRIVAL:
            self.arrival_time[cid] = self.time

            sid = self._acquire_server()

            if sid is not None:
                self.start_time[cid] = self.time
                depart_at = self.time + s_time
                self._schedule_departure(depart_at, sid, cid)
            else:
                self.queue.enqueue((cid, s_time, self.time))

            # luôn prime arrival kế tiếp (nếu có nguồn), ngay trước khi return
            if self.arrival_source is not None:
                nxt = self.arrival_source(self.time)
                if nxt is not None:
                    if len(nxt) == 2:
                        t_next, s_next = nxt
                        cid_next = self._next_cid()
                    else:
                        t_next, s_next, cid_next = nxt
                    if t_next < self.time:
                        raise ValueError("arrival_source returned time < current simulation time")
                    self.events.push((t_next, ARRIVAL, self.next_seq(), None, s_next, cid_next))

            return ("ARRIVAL", cid, self.time)
        else: #DEPARTURE
            arr = self.arrival_time.pop(cid)
            start = self.start_time.pop(cid)
            wait = start - arr
            resp = self.time - arr

            self.total_wait += wait
            self.total_respond += resp
            self.completed += 1

            if len(self.queue) == 0:
                self._release_server(sid)
            else:
                cid2, s_time2, arr_t2 = self.queue.dequeue()

                self.start_time[cid2] = self.time
                depart2 = self.time + s_time2
                self._schedule_departure(depart2, sid, cid2)
            return "DEPARTURE", cid, self.time, sid


    def run(self, until=None, max_events=None):
        processed = 0
        while True:
            if len(self.events) == 0:
                break
            if until is not None:
                next_t = self.events.peek()[0]
                if next_t > until:
                    break
            if max_events is not None and processed >= max_events:
                break

            self.step()
            processed += 1

            assert 0 <= self.busy <= self.c
            assert self.busy + len(self.free) == self.c


            if (until is not None) and (self.time >= until):
                break
        return processed

    def report(self):
        T = (self.time - self.t0) if self.t0 is not None else 0.0
        return {
            'time_horizon': T,
            'completed': self.completed,
            'avg_queue_length': (self.area_q / T) if T > 0 else 0.0,  # Lq̄
            'avg_number_in_system': ((self.area_q + self.area_busy) / T) if T > 0 else 0.0,  # L̄ = Lq̄ + busȳ
            'utilization': (self.area_busy / (T * self.c)) if T > 0 else 0.0,  # U
            'avg_wait': (self.total_wait / self.completed) if self.completed > 0 else 0.0,  # Wq̄
            'avg_response': (self.total_respond / self.completed) if self.completed > 0 else 0.0,  # R̄
            'throughput': (self.completed / T) if T > 0 else 0.0,  # X
        }


def make_list_source(pairs):
    # pairs: [(t0, s0), (t1, s1), ...]
    idx = 0
    def src(now):
        nonlocal idx
        if idx >= len(pairs):
            return None
        t, s = pairs[idx]
        idx += 1
        return (t, s)  # không trả cid; sim sẽ tự cấp
    return src

if __name__ == '__main__':
    sim = Simulator(2)
    sim.seed_first_arrival(0.0, 2)  # chỉ seed one-shot ban đầu
    sim.attach_arrival_source(make_list_source([(0, 3), (0, 4)]))
    sim.run()
    print(sim.report())

    sim2 = Simulator(1)
    sim2.seed_first_arrival(0.0, 3.0)
    sim2.attach_arrival_source(make_list_source([(1, 2)]))
    sim2.run()
    print(sim2.report())










