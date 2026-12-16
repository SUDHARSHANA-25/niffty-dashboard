from pathlib import Path
from zipfile import BadZipFile, ZipFile

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CSV_PATH = PROJECT_ROOT / "archive" / "data.csv"
DEFAULT_ZIP_PATH = PROJECT_ROOT / "archive.zip"


def find_csv_files(folder: str | Path = PROJECT_ROOT) -> list[Path]:
    """Return CSV files found in a folder and its subfolders."""
    folder_path = Path(folder).expanduser().resolve()
    if not folder_path.is_dir():
        raise NotADirectoryError(f"Dataset folder does not exist: {folder_path}")
    return sorted(path for path in folder_path.rglob("*.csv") if path.is_file())


def extract_zip(zip_path: str | Path, destination: str | Path) -> list[Path]:
    """Safely extract a ZIP archive and return the CSV files it contains."""
    archive_path = Path(zip_path).expanduser().resolve()
    destination_path = Path(destination).expanduser().resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(f"ZIP file does not exist: {archive_path}")

    destination_path.mkdir(parents=True, exist_ok=True)
    try:
        with ZipFile(archive_path) as archive:
            for entry in archive.infolist():
                target_path = (destination_path / entry.filename).resolve()
                if target_path != destination_path and destination_path not in target_path.parents:
                    raise ValueError(f"Unsafe path in ZIP archive: {entry.filename}")
            archive.extractall(destination_path)
    except BadZipFile as error:
        raise ValueError(f"The file is not a valid ZIP archive: {archive_path}") from error

    return find_csv_files(destination_path)


def load_csv(csv_path: str | Path = DEFAULT_CSV_PATH) -> pd.DataFrame:
    """Load a CSV file without assuming a fixed set of columns."""
    path = Path(csv_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"CSV file does not exist: {path}")
    return pd.read_csv(path)


if __name__ == "__main__":
    if not DEFAULT_CSV_PATH.is_file() and DEFAULT_ZIP_PATH.is_file():
        csv_files = extract_zip(DEFAULT_ZIP_PATH, DEFAULT_CSV_PATH.parent)
    else:
        csv_files = find_csv_files(DEFAULT_CSV_PATH.parent)

    if not csv_files:
        raise FileNotFoundError("No CSV files were found in the dataset folder.")

    for csv_file in csv_files:
        data = load_csv(csv_file)
        print(f"\nFile: {csv_file.relative_to(PROJECT_ROOT)}")
        print(f"Rows and columns: {data.shape}")
        print(f"Columns: {', '.join(map(str, data.columns))}")
        print(data.head())