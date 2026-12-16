"""
Script rekap otomatis hasil pengujian Proyek UAS dari CSV -> tabel Markdown siap tempel ke README.md.
Cara pakai:
    python3 src/analyze_tests.py tests/template_pengujian_uas.csv
"""
import csv
import sys
from collections import defaultdict


def to_float(val):
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "tests/template_pengujian_uas.csv"
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("est_dist_cm") or r.get("pointing_error_cm") or r.get("hit_target_1_0"):
                rows.append(r)

    if not rows:
        print("Belum ada baris data terisi di:", path)
        return

    print("\n### Rekap Akurasi Estimasi Jarak (STEREO)")
    print("| Target | Jarak Aktual (cm) | Rata-rata Estimasi (cm) | Rata-rata Error Absolut (cm) | Error (%) |")
    print("|---|---:|---:|---:|---:|")
    dist_groups = defaultdict(list)
    for r in rows:
        if r.get("mode", "").upper() != "STEREO":
            continue
        act = to_float(r.get("actual_dist_cm"))
        est = to_float(r.get("est_dist_cm"))
        if act is not None and est is not None:
            dist_groups[(r["target"], act)].append(est)

    for (target, act), ests in sorted(dist_groups.items()):
        mean_est = sum(ests) / len(ests)
        mean_err = sum(abs(e - act) for e in ests) / len(ests)
        pct = (mean_err / act) * 100.0
        print(f"| `{target}` | {act:.0f} | {mean_est:.2f} | {mean_err:.2f} | {pct:.2f}% |")

    print("\n### Rekap Perbandingan STEREO vs MONOCULAR (Pointing Error & Success Rate)")
    print("| Mode | Jarak (cm) | N | Rata-rata Pointing Error (cm) | Success Rate (%) | Rata-rata Response Time (ms) |")
    print("|---|---:|---:|---:|---:|---:|")
    mode_groups = defaultdict(list)
    for r in rows:
        act = to_float(r.get("actual_dist_cm"))
        if act is not None:
            mode_groups[(r.get("mode", "").upper(), act)].append(r)

    for (mode, act), grp in sorted(mode_groups.items()):
        p_errs = [to_float(x.get("pointing_error_cm")) for x in grp]
        p_errs = [x for x in p_errs if x is not None]
        hits = [to_float(x.get("hit_target_1_0")) for x in grp]
        hits = [x for x in hits if x is not None]
        resps = [to_float(x.get("response_ms")) for x in grp]
        resps = [x for x in resps if x is not None]

        m_perr = f"{sum(p_errs)/len(p_errs):.2f}" if p_errs else "-"
        s_rate = f"{(sum(hits)/len(hits))*100.0:.1f}%" if hits else "-"
        m_resp = f"{sum(resps)/len(resps):.1f}" if resps else "-"
        print(f"| **{mode}** | {act:.0f} | {len(grp)} | {m_perr} | {s_rate} | {m_resp} |")


if __name__ == "__main__":
    main()
