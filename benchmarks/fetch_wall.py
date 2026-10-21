"""Download and verify the public assets for wall_control.py; extract only what is used."""
import hashlib
import subprocess
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1] / 'demo_outputs/assets'
REV = '85a24602099d397264d5b30461ad7f3bfd726ca1'
ASSETS = [
    ('outputs.zip', 'https://osf.io/download/xvzs4/',
     '425b0d8c2a4194d3ec996b553575f69409aa5714176b063d8401789db9179482'),
    ('wall_single.zip', 'https://osf.io/download/49rnx/',
     '2b4ae4ed0ad03b337efac637f17752e7e7e27f864fec39dc25b51fef490c980d'),
    ('dinov2-pinned.zip', f'https://github.com/facebookresearch/dinov2/archive/{REV}.zip',
     'e8bef7928fa7f4f6a6202104f5aff4fabe829f869e3482c6a9985f9666adec26'),
    ('dinov2_vits14_pretrain.pth', 'https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth',
     'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'),
]


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, url, expected in ASSETS:
        path = ROOT / name
        if not path.exists():
            subprocess.run(['curl', '-fL', '--retry', '2', '-o', str(path), url], check=True)
        with path.open('rb') as f:
            actual = hashlib.file_digest(f, 'sha256').hexdigest()
        if actual != expected:
            raise ValueError(f'{path}: incomplete or mismatched download; expected {expected}, got {actual}')
        print('verified', name, flush=True)
        if name.endswith('.zip'):
            with ZipFile(path) as archive:
                for member in archive.namelist():
                    wanted = (member.startswith('outputs/wall_single/') and member.endswith(('.pth', '.yaml')))
                    wanted |= member.startswith('wall_single/') and member.count('/') == 1 and member.endswith('.pth')
                    wanted |= name == 'dinov2-pinned.zip' and member.startswith(f'dinov2-{REV}/')
                    if wanted and (ROOT / member).resolve().is_relative_to(ROOT.resolve()):
                        archive.extract(member, ROOT)


if __name__ == '__main__':
    main()
