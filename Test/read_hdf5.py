import argparse

import h5py


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Print HDF5 structure recursively.")
    parser.add_argument(
        "--h5_path",
        default="Data/episode0.hdf5",
        help="Path to HDF5 file.",
    )
    return parser.parse_args()


def print_h5_recursive_simple(file_path: str) -> None:
    """简洁的递归打印函数."""

    def print_recursive(obj: h5py.Group, prefix: str = "") -> None:
        for key in obj.keys():
            item = obj[key]
            full_path = f"{prefix}/{key}" if prefix else key

            if hasattr(item, "shape"):
                print(f"{full_path}: shape={item.shape}, dtype={item.dtype}")
            else:
                print(f"{full_path}/")
                print_recursive(item, full_path)

    with h5py.File(file_path, "r") as f:
        print("HDF5 file structure:")
        print_recursive(f)


if __name__ == "__main__":
    args = parse_args()
    print_h5_recursive_simple(args.h5_path)
