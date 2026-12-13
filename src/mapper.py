#!/usr/bin/env python3
"""
Phase 3 - Hadoop MapReduce Streaming Mapper
Task: Country-Level Sales Revenue, Total Units Sold & Line Item Count
Input CSV columns:
  0:Invoice, 1:StockCode, 2:Description, 3:Quantity, 4:InvoiceDate,
  5:Price, 6:CustomerID, 7:Country, 8:TotalAmount, 9:Year, 10:Month, 11:YearMonth
Output (stdout):
  Country\tTotalAmount,Quantity,1
"""

import sys

def main():
    write = sys.stdout.write
    for line in sys.stdin:
        line = line.strip()
        if not line or line.startswith("Invoice,"):
            continue
        parts = line.split(",")
        if len(parts) < 9:
            continue
        try:
            qty = int(parts[3])
            country = parts[7]
            amt = float(parts[8])
            if country:
                write(f"{country}\t{amt:.2f},{qty},1\n")
        except ValueError:
            continue

if __name__ == "__main__":
    main()
