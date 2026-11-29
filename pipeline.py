import operator
import random
from collections import defaultdict

random.seed(42)


class ReservoirSample:
    @staticmethod
    def sample(stream, s):
        S = []
        n = 0

        for item in stream:
            if n < s:
                S.append(item)
            else:
                changed_index = random.randint(0, n)
                if changed_index < s:
                    S[changed_index] = item
            n += 1

        return S

    @staticmethod
    def sample_index(s, n):
        if n < s:
            return n
        else:
            changed_index = random.randint(0, n)
            if changed_index < s:
                return changed_index
        return None


class TriestBase:
    def __init__(self, M):
        if M < 6:
            raise ValueError("M should be at least 6.")

        self.M = M
        self.S = [None] * M
        self.global_counter = 0
        self.local_counter = defaultdict(int)
        self.neighbors = defaultdict(set)
        self.t = 0

    def execute(self, stream):
        for edge in stream:
            self.t += 1
            sample_index = self.sample_edge(edge)
            if sample_index is None:
                continue
            self.S[sample_index] = edge
            self.update_counters(operator.add, edge)

            u, v = edge
            self.neighbors[u].add(v)
            self.neighbors[v].add(u)

    def sample_edge(self, edge):
        if self.t <= self.M:
            return self.t - 1
        index = ReservoirSample.sample_index(self.M, self.t - 1)
        if index is None:
            return None
        sample = self.S[index]
        self.S[index] = None

        u, v = sample

        self.neighbors[u].discard(v)
        self.neighbors[v].discard(u)

        self.update_counters(operator.sub, sample)
        return index

    def update_counters(self, ops, edge):
        u, v = edge
        neighbors = self.neighbors[u] & self.neighbors[v]

        for c in neighbors:
            self.global_counter = ops(self.global_counter, 1)
            self.local_counter[u] = ops(self.local_counter[u], 1)
            self.local_counter[v] = ops(self.local_counter[v], 1)
            self.local_counter[c] = ops(self.local_counter[c], 1)

    def _get_estimate_factor(self):
        tx = self.t
        Mx = self.M

        factor = (tx * (tx - 1) * (tx - 2)) / (Mx * (Mx - 1) * (Mx - 2))
        return max(1, factor)

    def get_estimate_global_counter(self):
        factor = self._get_estimate_factor()
        return factor * self.global_counter

    def get_estimate_local_counter(self, node):
        factor = self._get_estimate_factor()
        return factor * self.local_counter[node]


class TriestIMPR:
    def __init__(self, M):
        if M < 6:
            raise ValueError("M should be at least 6.")

        self.M = M
        self.S = [None] * M
        self.global_counter = 0
        self.local_counter = defaultdict(int)
        self.neighbors = defaultdict(set)
        self.t = 0

    def execute(self, stream):
        for edge in stream:
            self.t += 1

            self.update_counters(edge)
            sample_index = self.sample_edge(edge)

            if sample_index is None:
                continue
            self.S[sample_index] = edge

            u, v = edge
            self.neighbors[u].add(v)
            self.neighbors[v].add(u)

    def sample_edge(self, edge):
        if self.t <= self.M:
            return self.t - 1

        index = ReservoirSample.sample_index(self.M, self.t - 1)
        if index is None:
            return None

        sample = self.S[index]
        self.S[index] = None

        u, v = sample

        self.neighbors[u].discard(v)
        self.neighbors[v].discard(u)
        return index

    def update_counters(self, edge):
        u, v = edge
        neighbors = self.neighbors[u] & self.neighbors[v]
        weight = self._get_counter_weight()

        for c in neighbors:
            self.global_counter = self.global_counter + weight
            self.local_counter[u] = self.local_counter[u] + weight
            self.local_counter[v] = self.local_counter[v] + weight
            self.local_counter[c] = self.local_counter[c] + weight

    def _get_counter_weight(self):
        tx = self.t
        Mx = self.M

        weight = ((tx - 1) * (tx - 2)) / (Mx * (Mx - 1))
        return max(weight, 1)

    def get_estimate_global_counter(self):
        return self.global_counter

    def get_estimate_local_counter(self, node):
        return self.local_counter[node]
