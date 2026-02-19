def load_wine_csv(path, has_type=False):
    X = []
    y = []

    with open(path, "r", encoding="utf-8") as f:
        lines = f.read().strip().split("\n")

    rows = lines[1:]  # skip header

    for row_idx, row in enumerate(rows):
        parts = row.split(",")

        if has_type:
            # winequalityN.csv
            if len(parts) < 13:
                # malformed row, skip
                continue

            features = parts[1:-1]
            quality_str = parts[-1]
        else:
            # WintQT.csv
            if len(parts) < 13:
                continue

            features = parts[:-2]
            quality_str = parts[-2]

        # skip rows with missing values
        if any(x.strip() == "" for x in features):
            continue

        try:
            features = [float(x) for x in features]
            quality = float(quality_str)
        except ValueError:
            # skip rows with non-numeric junk
            continue

        X.append(features)
        y.append(int(quality)) 

    return X, y
