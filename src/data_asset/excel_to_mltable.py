import argparse
import os
import pandas as pd


def write_mltable(folder: str, filename: str):
    content = f"""paths:
  - file: ./{filename}
transformations:
  - read_delimited:
      delimiter: ","
      encoding: "utf8"
      header: all_files_same_headers
"""
    with open(os.path.join(folder, "MLTable"), "w", encoding="utf-8") as f:
        f.write(content)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--excel_path", type=str, required=True)
    parser.add_argument("--out_folder", type=str, required=True)
    parser.add_argument("--sheet_name", type=str, default=None)
    args = parser.parse_args()

    os.makedirs(args.out_folder, exist_ok=True)

    df = pd.read_excel(args.excel_path, sheet_name=args.sheet_name, engine="openpyxl")
    out_csv = os.path.join(args.out_folder, "data.csv")
    df = pd.read_excel(
    args.excel_path,
    sheet_name=args.sheet_name if args.sheet_name is not None else 0,
    engine="openpyxl")


    write_mltable(args.out_folder, "data.csv")

    print("✅ Wrote:", out_csv)
    print("✅ Wrote:", os.path.join(args.out_folder, "MLTable"))
    print("Shape:", df.shape)
    print("Columns:", list(df.columns))

if __name__ == "__main__":
    main()
