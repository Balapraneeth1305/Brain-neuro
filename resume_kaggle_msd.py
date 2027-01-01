"""Resume the public Kaggle brain tumour dataset archive download."""
from pathlib import Path
import re
import time
import requests

URL = 'https://www.kaggle.com/api/v1/datasets/download/thisisrick25/medical-segmentation-decathlon-brain-tumour'
ARCHIVE = Path('.runtime/kaggle/datasets/thisisrick25/medical-segmentation-decathlon-brain-tumour/1.archive')
TOTAL = 7940128641

def main():
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(20):
        offset = ARCHIVE.stat().st_size if ARCHIVE.exists() else 0
        if offset == TOTAL:
            print('Archive complete', flush=True)
            return
        if offset > TOTAL:
            raise ValueError('Unexpected archive size')
        try:
            with requests.get(URL, headers={'Range': f'bytes={offset}-'}, stream=True, timeout=(60, 120)) as response:
                response.raise_for_status()
                match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
                if response.status_code != 206 or not match or int(match[1]) != offset or int(match[3]) != TOTAL:
                    raise ValueError('Server did not return the expected byte range; partial file preserved')
                next_report = offset + 256 * 1024**2
                with ARCHIVE.open('ab') as output:
                    for chunk in response.iter_content(1024 * 1024):
                        if chunk:
                            output.write(chunk)
                            offset += len(chunk)
                            if offset >= next_report:
                                print(f'{offset / TOTAL:.1%} downloaded', flush=True)
                                next_report += 256 * 1024**2
        except requests.RequestException as exc:
            print(f'Download interrupted ({type(exc).__name__}); retrying', flush=True)
            time.sleep(min(30, 2 ** attempt))
    raise RuntimeError('Download retry limit reached; partial archive preserved')

if __name__ == '__main__':
    main()
