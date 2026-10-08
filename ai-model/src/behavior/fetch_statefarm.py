import struct
import sys
import zipfile
import zlib
from pathlib import Path

from huggingface_hub import HfFileSystem, get_session, hf_hub_url

AI_ROOT = Path(__file__).resolve().parents[2]
TARGET = AI_ROOT / "data" / "raw" / "statefarm"
REPO_ID = "gymprathap/Driver-Distracted-Dataset"
FILENAME = "Distracted-Driver-Detection-Dataset.zip"
CHUNK = 8 * 2 ** 20


def remote_infos():
    fs = HfFileSystem()
    with fs.open(f"datasets/{REPO_ID}/{FILENAME}", "rb", block_size=2 ** 20) as handle:
        return zipfile.ZipFile(handle).infolist()


def download_range(url, start, end, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected = end - start
    done = destination.stat().st_size if destination.exists() else 0
    session = get_session()
    while done < expected:
        headers = {"Range": f"bytes={start + done}-{end - 1}"}
        with session.get(url, headers=headers, stream=True, timeout=60, allow_redirects=True) as response:
            response.raise_for_status()
            if response.status_code != 206:
                raise RuntimeError(f"Máy chủ không hỗ trợ tải theo dải byte: {response.status_code}")
            with open(destination, "ab") as handle:
                last_report = done
                for chunk in response.iter_content(CHUNK):
                    handle.write(chunk)
                    done += len(chunk)
                    if done - last_report >= 100 * 2 ** 20:
                        print(f"  {done / 2 ** 20:.0f}/{expected / 2 ** 20:.0f} MB", flush=True)
                        last_report = done
    return destination


def extract_entries(block_path, block_start, infos):
    written = 0
    with open(block_path, "rb") as handle:
        for info in infos:
            output = TARGET / info.filename
            if output.exists() and output.stat().st_size == info.file_size:
                written += 1
                continue
            handle.seek(info.header_offset - block_start)
            header = handle.read(30)
            if header[:4] != b"PK\x03\x04":
                raise RuntimeError(f"Header zip không hợp lệ: {info.filename}")
            name_length, extra_length = struct.unpack("<HH", header[26:30])
            handle.seek(name_length + extra_length, 1)
            payload = handle.read(info.compress_size)
            if info.compress_type == zipfile.ZIP_DEFLATED:
                data = zlib.decompressobj(-15).decompress(payload)
            elif info.compress_type == zipfile.ZIP_STORED:
                data = payload
            else:
                raise RuntimeError(f"Kiểu nén không hỗ trợ: {info.compress_type}")
            if zlib.crc32(data) & 0xFFFFFFFF != info.CRC:
                raise RuntimeError(f"Sai CRC: {info.filename}")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(data)
            written += 1
    return written


def main():
    infos = remote_infos()
    url = hf_hub_url(REPO_ID, FILENAME, repo_type="dataset")
    groups = {
        "csv": [i for i in infos if i.filename == "driver_imgs_list.csv"],
        "train": [i for i in infos if i.filename.startswith("imgs/train/") and not i.is_dir()],
    }
    offsets = sorted(i.header_offset for i in infos)
    for name, selected in groups.items():
        start = min(i.header_offset for i in selected)
        last = max(i.header_offset for i in selected)
        following = [offset for offset in offsets if offset > last]
        if not following:
            raise RuntimeError("Không xác định được điểm kết thúc khối")
        end = following[0]
        block = TARGET / "_blocks" / f"{name}.bin"
        print(f"Tải khối {name}: {len(selected)} mục, {(end - start) / 2 ** 20:.1f} MB", flush=True)
        download_range(url, start, end, block)
        count = extract_entries(block, start, selected)
        print(f"Đã giải nén {count} mục của khối {name}", flush=True)
    for block in (TARGET / "_blocks").glob("*.bin"):
        block.unlink()
    print("Hoàn tất", flush=True)


if __name__ == "__main__":
    sys.exit(main())
