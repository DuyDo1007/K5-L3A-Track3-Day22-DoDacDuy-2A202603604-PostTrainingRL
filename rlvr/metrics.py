"""Pass-at-k and paired, family-stratified intervals."""

from __future__ import annotations

import math
import random
from collections import defaultdict


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and len(value) > 0


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_strict_int(n) and _is_strict_int(c) and _is_strict_int(k)):
        raise ValueError("n, c, k must be ints")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Require 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, and families must be dicts")
    if not _is_strict_int(iters) or iters < 1:
        raise ValueError("iters must be a positive int")
    if not _is_strict_int(seed):
        raise ValueError("seed must be an int")

    keys_a = set(a.keys())
    if not keys_a or keys_a != set(b.keys()) or keys_a != set(families.keys()):
        raise ValueError("a, b, and families must have the same non-empty set of IDs")

    by_family: dict[str, list[tuple[str, float]]] = defaultdict(list)
    deltas_all: list[float] = []
    for row_id in sorted(keys_a):
        if not _is_nonempty_str(row_id):
            raise ValueError("All IDs must be non-empty strings")
        va = a[row_id]
        vb = b[row_id]
        fam = families[row_id]
        if not _is_finite_number(va) or not _is_finite_number(vb):
            raise ValueError(f"Non-finite value for id {row_id!r}")
        if not _is_nonempty_str(fam):
            raise ValueError(f"Invalid family name for id {row_id!r}")
        delta = float(va) - float(vb)
        deltas_all.append(delta)
        by_family[fam].append((row_id, delta))

    grouped_deltas: list[list[float]] = [
        [d for _, d in sorted(by_family[fam], key=lambda x: x[0])]
        for fam in sorted(by_family.keys())
    ]

    total_n = len(deltas_all)
    point_est = float(sum(deltas_all) / total_n)

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for fam_deltas in grouped_deltas:
            m = len(fam_deltas)
            for _ in range(m):
                total += fam_deltas[rng.randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (point_est, float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not isinstance(k_list, (tuple, list)):
        raise ValueError("k_list must be a sequence of positive ints")
    ks = list(k_list)
    if len(set(ks)) != len(ks) or any(not _is_strict_int(k) or k < 1 for k in ks):
        raise ValueError("k_list must contain unique positive ints")

    if not rows:
        return {}

    by_ckpt: dict[str, list[dict]] = defaultdict(list)
    pair_family: dict[tuple[str, str], str] = {}
    pair_sample_indices: dict[tuple[str, str], set[int]] = defaultdict(set)
    pair_greedy_count: dict[tuple[str, str], int] = defaultdict(int)
    pair_sampled_count: dict[tuple[str, str], int] = defaultdict(int)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        row_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(fam) and _is_nonempty_str(row_id)):
            raise ValueError("checkpoint, family, and id must be non-empty strings")
        if not _is_strict_int(sample_idx) or sample_idx < 0:
            raise ValueError(f"Invalid sample_idx: {sample_idx!r}")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, and truncated must be bools")
        if not _is_strict_int(correct) or correct not in (0, 1):
            raise ValueError(f"Invalid correct value: {correct!r}")
        if not _is_strict_int(length) or length < 0:
            raise ValueError(f"Invalid length: {length!r}")

        pair = (ckpt, row_id)
        if pair in pair_family and pair_family[pair] != fam:
            raise ValueError(f"Conflicting family for {pair!r}")
        pair_family[pair] = fam

        if sample_idx in pair_sample_indices[pair]:
            raise ValueError(f"Duplicate sample_idx {sample_idx} for {pair!r}")
        pair_sample_indices[pair].add(sample_idx)

        if greedy:
            pair_greedy_count[pair] += 1
        else:
            pair_sampled_count[pair] += 1

        by_ckpt[ckpt].append(row)

    for pair in pair_family:
        if pair_greedy_count[pair] != 1:
            raise ValueError(f"Expected exactly 1 greedy row for {pair!r}, got {pair_greedy_count[pair]}")
        n_sampled = pair_sampled_count[pair]
        if n_sampled < 1:
            raise ValueError(f"Expected at least 1 sampled row for {pair!r}")
        for k in ks:
            if k > n_sampled:
                raise ValueError(f"k={k} exceeds sampled count {n_sampled} for {pair!r}")

    def _aggregate_group(group_rows: list[dict]) -> dict[str, float]:
        sampled_by_id: dict[str, list[int]] = defaultdict(list)
        greedy_corrects: list[int] = []
        for r in group_rows:
            if r["greedy"]:
                greedy_corrects.append(r["correct"])
            else:
                sampled_by_id[r["id"]].append(r["correct"])

        stats: dict[str, float] = {}
        ids = list(sampled_by_id.keys())
        for k in ks:
            vals = [pass_at_k(len(sampled_by_id[i]), sum(sampled_by_id[i]), k) for i in ids]
            stats[f"pass_at_{k}"] = float(sum(vals) / len(vals))

        total = len(group_rows)
        stats["greedy_accuracy"] = float(sum(greedy_corrects) / len(greedy_corrects))
        stats["format_rate"] = float(sum(1 for r in group_rows if r["formatted"]) / total)
        stats["truncation_rate"] = float(sum(1 for r in group_rows if r["truncated"]) / total)
        stats["mean_length"] = float(sum(r["length"] for r in group_rows) / total)
        return stats

    result: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt.keys()):
        ckpt_rows = by_ckpt[ckpt]
        by_fam: dict[str, list[dict]] = defaultdict(list)
        for r in ckpt_rows:
            by_fam[r["family"]].append(r)

        entry = _aggregate_group(ckpt_rows)
        entry["by_family"] = {
            fam: _aggregate_group(by_fam[fam]) for fam in sorted(by_fam.keys())
        }
        result[ckpt] = entry

    return result
