import os

label_folders = [
    "dataset/train/labels",
    "dataset/valid/labels",
    "dataset/test/labels"
]

# mapping: old → new
mapping = {
    0: 0,  # crack
    1: 0,
    2: 0,
    3: 0,
    4: 1,  # ravelling
    5: 2,  # rutting
    7: 3   # pothole
}

for folder in label_folders:
    for file in os.listdir(folder):
        path = os.path.join(folder, file)

        with open(path, "r") as f:
            lines = f.readlines()

        new_lines = []

        for line in lines:
            parts = line.strip().split()
            old_class = int(parts[0])

            if old_class in mapping:
                new_class = mapping[old_class]
                parts[0] = str(new_class)
                new_lines.append(" ".join(parts))
            # else: skip (removes class 6)

        with open(path, "w") as f:
            f.write("\n".join(new_lines))