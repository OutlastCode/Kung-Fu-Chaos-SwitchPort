#!/usr/bin/env python3
"""Create a local SDK overlay from hash-verified packages; never modify /opt."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,urllib.request
root=Path(__file__).resolve().parent.parent
system=Path(os.environ.get('SYSTEM_DEVKITPRO','/opt/devkitpro'))
sdk=root/'build/sdk/opt/devkitpro';sdk.mkdir(parents=True,exist_ok=True)
cache=root/'build/sdk-packages';cache.mkdir(parents=True,exist_ok=True)
for package in json.loads((root/'docs/switch-sdk-packages.json').read_text()):
    archive=cache/package['filename']
    if not archive.exists():
        for key in ['official_url','archive_url']:
            try:
                with urllib.request.urlopen(package[key]) as response,archive.open('wb') as dest:shutil.copyfileobj(response,dest)
                break
            except Exception as error:
                if archive.exists():archive.unlink()
                print(f"{key}: {error}")
    if not archive.exists() or hashlib.sha256(archive.read_bytes()).hexdigest()!=package['sha256']:
        raise SystemExit('Package hash verification failed: '+package['filename'])
    subprocess.run(['tar','-xf',str(archive),'-C',str(root/'build/sdk')],check=True)
for name in ['cmake','devkitA64','libnx','tools']:
    target=sdk/name
    if not target.exists():target.symlink_to(system/name,target_is_directory=True)
wrapper=sdk/'portlibs/switch/bin';wrapper.mkdir(exist_ok=True)
for file in (system/'portlibs/switch/bin').iterdir():
    if not (wrapper/file.name).exists():shutil.copy2(file,wrapper/file.name)
for file in (sdk/'portlibs/switch').rglob('*'):
    if file.is_file() and file.suffix in ['.pc','.cmake']:
        file.write_text(file.read_text().replace('/opt/devkitpro',str(sdk)))
print(sdk)
