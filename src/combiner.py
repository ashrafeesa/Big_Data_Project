#!/usr/bin/env python3
"""
Phase 3 - Hadoop MapReduce Streaming Combiner
Performs local map-side pre-aggregation per Country to minimize shuffle I/O
between Mapper and Reducer.
Input (stdin):  Country\tTotalAmount,Quantity,Count
Output (stdout): Country\tPartialAmount,PartialQuantity,PartialCount
"""

import sys

def main():
    write = sys.stdout.write
    current_country = None
    sum_amt = 0.0
    sum_qty = 0
    sum_cnt = 0

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            country, vals = line.split("\t", 1)
            amt_s, qty_s, cnt_s = vals.split(",")
            amt = float(amt_s)
            qty = int(qty_s)
            cnt = int(cnt_s)
        except ValueError:
            continue

        if country == current_country:
            sum_amt += amt
            sum_qty += qty
            sum_cnt += cnt
        else:
            if current_country is not None:
                write(f"{current_country}\t{sum_amt:.2f},{sum_qty},{sum_cnt}\n")
            current_country = country
            sum_amt = amt
            sum_qty = qty
            sum_cnt = cnt

    if current_country is not None:
        write(f"{current_country}\t{sum_amt:.2f},{sum_qty},{sum_cnt}\n")

if __name__ == "__main__":
    main()
