
import numpy as np
from pathlib import Path

file_path = Path(input("Enter the full path of your NPZ file: ").strip().strip('"'))

if not file_path.exists():
    print("File not found!")
else:
    with np.load(file_path, allow_pickle=False) as data:
        print("\nAvailable arrays:", data.files)

        for name in data.files:
            arr = data[name]

            print("\n" + "=" * 50)
            print("Array:", name)
            print("Shape:", arr.shape)
            print("Data type:", arr.dtype)

            if arr.dtype.names:
                print("Fields:", arr.dtype.names)
                print(arr[:5])
            else:
                print(arr)
