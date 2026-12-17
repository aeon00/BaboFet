#!/usr/bin/env python3
"""
get_msm_hocr.py - download the HOCR build of MSM (needed by the strain configs).

FSL's msm can be built without HOCR: then `msm -p` lists no --regoption, and configs
that use --dopt=HOCR / --regoption (robinson18_aMSM_long, proposed_aMSM_baboon*) stop
at "unknown option". The authors distribute HOCR builds as binaries in the GitHub
release 'v3.0FSL' of ecr05/MSM_HOCR ("FSL 6 compatible MSM"): one for CentOS-like
Linux, one for Ubuntu, one for macOS. The fMRIPrep and HCP pipeline containers fetch
msm_ubuntu_v3 from that same release.

Licence: research, non-commercial use only (ELC and FastPD libraries).

This script only downloads the file and makes it executable. It does not run it;
`bash run_config_sweep.sh check` (or `get-hocr`) then tests its libraries (ldd) and
its option list (-p) on your machine.

Usage:
    python get_msm_hocr.py                       # picks the build for this Linux
    python get_msm_hocr.py --asset msm_ubuntu_v3 # choose it yourself
    python get_msm_hocr.py --dry-run             # show what would be downloaded
"""
import argparse
import json
import os
import stat
import sys
import urllib.request

REPO = "ecr05/MSM_HOCR"
HERE = os.path.dirname(os.path.abspath(__file__))


def os_family():
    """'centos' for RHEL-like systems (CentOS, Rocky, Alma, Fedora), 'ubuntu' for
    Debian-like ones, 'mac' for macOS."""
    if sys.platform == "darwin":
        return "mac"
    info = {}
    try:
        for line in open("/etc/os-release"):
            if "=" in line:
                k, v = line.rstrip().split("=", 1)
                info[k] = v.strip('"').lower()
    except OSError:
        pass
    ids = (info.get("ID", "") + " " + info.get("ID_LIKE", "")).split()
    if any(i in ids for i in ("rhel", "centos", "rocky", "almalinux", "fedora", "ol")):
        return "centos"
    if any(i in ids for i in ("ubuntu", "debian")):
        return "ubuntu"
    return "centos"


def assets_from_api(tag):
    url = f"https://api.github.com/repos/{REPO}/releases/tags/{tag}"
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            d = json.load(r)
        return {a["name"]: a["browser_download_url"] for a in d.get("assets", [])}
    except Exception as e:                     # no network, rate limit, proxy...
        print(f"  (GitHub API not reachable: {e}; trying the usual file names)")
        return {}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--tag", default="v3.0FSL")
    p.add_argument("--asset", help="file name in the release (default: chosen for this OS)")
    p.add_argument("--out", default=os.path.join(HERE, "bin", "msm_hocr"))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    fam = os_family()
    assets = assets_from_api(args.tag)
    if assets:
        print("  files in release", args.tag + ":", ", ".join(sorted(assets)))
    if args.asset:
        name = args.asset
    else:
        pick = [n for n in sorted(assets) if fam in n.lower() and "v3" in n.lower()]
        name = pick[0] if pick else f"msm_{fam}_v3"
    url = assets.get(name, f"https://github.com/{REPO}/releases/download/{args.tag}/{name}")
    print(f"  this system looks {fam}-like -> {name}\n  {url}\n  -> {args.out}")
    if args.dry_run:
        return
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    tmp = args.out + ".part"
    try:
        urllib.request.urlretrieve(url, tmp)
    except Exception as e:
        sys.exit(f"  download failed: {e}\n  Download {url} on a machine with internet, copy it to "
                 f"{args.out} and run: chmod 755 {args.out}")
    size = os.path.getsize(tmp)
    with open(tmp, "rb") as fh:
        magic = fh.read(4)
    if size < 1_000_000 or magic not in (b"\x7fELF", b"\xcf\xfa\xed\xfe"):
        os.remove(tmp)
        sys.exit(f"  {name}: got {size} bytes that are not an executable (wrong file name?). "
                 f"See https://github.com/{REPO}/releases and pass --asset NAME")
    os.replace(tmp, args.out)
    os.chmod(args.out, os.stat(args.out).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"  saved {size / 1e6:.1f} MB -> {args.out}\n  next: bash run_config_sweep.sh check")


if __name__ == "__main__":
    main()
