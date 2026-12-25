# Shared OfficeRL-500 / Spreadsheet-RL LibreOffice base additions for cua-desktop-office.
# Only ARG, ENV and RUN are permitted in an Environment Dockerfile fragment.
ARG OFFICERL_COMMIT=45c6a0329c968ccd27c8b2516b4795317241a410
ARG OFFICERL_ARCHIVE_SHA256=17b6ef4aa17fb5d90a4768540a5e2c3bc9145d7cbfa1c70e42df1cb20258d114
RUN python3 -c 'import hashlib, pathlib, shutil, tarfile, urllib.request; commit = "45c6a0329c968ccd27c8b2516b4795317241a410"; archive = f"https://codeload.github.com/baidu-frontier-research/OfficeRL/tar.gz/{commit}"; data = urllib.request.urlopen(archive, timeout=120).read(); assert hashlib.sha256(data).hexdigest() == "17b6ef4aa17fb5d90a4768540a5e2c3bc9145d7cbfa1c70e42df1cb20258d114", "OfficeRL archive digest mismatch"; path = pathlib.Path("/tmp/officerl.tgz"); path.write_bytes(data); tarfile.open(path).extractall("/opt", filter="data"); source = pathlib.Path(f"/opt/OfficeRL-{commit}/officerl_rules"); shutil.rmtree("/opt/officerl_rules", ignore_errors=True); shutil.move(str(source), "/opt/officerl_rules"); shutil.rmtree(f"/opt/OfficeRL-{commit}", ignore_errors=True); path.unlink()'
RUN (id -u user >/dev/null 2>&1 || useradd -M -s /bin/bash user) \
 && mkdir -p /home/user/Desktop /home/user/Documents /home/user/Pictures /home/user/Downloads \
      /home/user/projects /home/user/.config/libreoffice/4/user /home/user/.config/vlc \
 && touch /home/user/.Xauthority \
 && printf '%s' '<oor:items xmlns:oor="http://openoffice.org/2001/registry" xmlns:xs="http://www.w3.org/2001/XMLSchema" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"></oor:items>' \
      > /home/user/.config/libreoffice/4/user/registrymodifications.xcu \
 && printf '%s\n' 'qt-privacy-ask=0' 'metadata-network-access=0' 'aout=1' > /home/user/.config/vlc/vlcrc \
 && ln -sf /usr/bin/chromium /usr/local/bin/google-chrome \
 && chown -R user:user /home/user
