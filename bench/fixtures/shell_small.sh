set +e
echo "### uname/versione"; uname -r; cat /etc/os-release | head -2; hostname
echo "### lsblk"; lsblk -o NAME,SIZE,FSTYPE,LABEL,PARTLABEL,MOUNTPOINTS
echo "### rete"; ip -br addr; ip route
echo "### firstboot"; cat /var/lib/aibox/firstboot-done; df -h / /data
echo "### servizi in errore"; systemctl --failed --no-legend
echo "### servizi chiave"; for u in ssh nftables systemd-networkd systemd-resolved systemd-timesyncd aibox-protect-disks aibox-firstboot aibox-health.timer unattended-upgrades; do printf '%-28s %s\n' $u "$(systemctl is-active $u)"; done
echo "### firewall"; sudo nft list ruleset | head -40
echo "### sshd effettivo"; sudo sshd -T | grep -E '^(passwordauthentication|permitrootlogin|allowusers|pubkeyauthentication)'
echo "### tensorfold (senza GPU: errore atteso)"; systemctl is-active tensorfold; journalctl -u tensorfold -n 6 --no-pager | cut -c1-200
echo "### driver NVIDIA"; modinfo nvidia 2>&1 | grep -E 'filename|version|signer|sig_key' ; ls /lib/modules/$(uname -r)/kernel/nvidia* 2>/dev/null | head -3
echo "### hardening: nessun montaggio di altri dischi"; findmnt -rn -o SOURCE,TARGET | grep -E '^/dev' 
echo "### SecureBoot"; (mokutil --sb-state || dmesg | grep -i 'secure boot') 2>&1 | head -3
echo "### mDNS/hostname"; resolvectl status 2>/dev/null | grep -iE 'mdns|Link 2' | head -3
echo "### aibox status"; aibox status 2>&1 | head -30
echo "### politica di riavvio di tensorfold.service"; systemctl show tensorfold -p Restart -p RestartUSec -p StartLimitBurst -p StartLimitIntervalUSec -p User -p LimitMEMLOCK
echo "### test riavvio automatico (unita' sostitutiva con la stessa politica)"
sudo systemd-run -q --unit=rtest -p Restart=on-failure -p RestartSec=2 sleep 1000; sleep 1
sudo kill -9 "$(systemctl show rtest -p MainPID --value)"; sleep 5
echo "rtest: $(systemctl is-active rtest) NRestarts=$(systemctl show rtest -p NRestarts --value)"; sudo systemctl stop rtest
echo "### protezione dischi"; journalctl -b -u aibox-protect-disks --no-pager | tail -3; sudo /usr/local/sbin/aibox-protect-disks
echo "### healthcheck (servizio non attivo = nessuna azione)"; sudo /usr/local/sbin/aibox-healthcheck; echo "rc=$?"
echo "### permessi"; stat -c '%a %U %n' /etc/sudoers.d /etc/sudoers.d/aibox /etc/systemd/system/tensorfold.service /usr/local/bin/aibox /home/admin/.ssh/authorized_keys
echo "### disco estraneo (cercato per etichetta): deve essere in sola lettura"; lsblk -o NAME,SIZE,LABEL,RO
F=$(lsblk -nrpo NAME,LABEL | awk '$2=="ESTRANEO"{print $1}'); echo "estraneo=$F"
echo "ro estraneo=$(sudo blockdev --getro $F)"
echo "scrittura sul disco estraneo:"; sudo dd if=/dev/zero of=$F bs=512 count=1 conv=notrunc 2>&1 | tail -1
sudo mount -o rw $F /mnt 2>&1 | tail -1; findmnt -no OPTIONS /mnt | grep -qw ro && echo "montaggio solo in lettura (bene)" || echo "MONTATO IN SCRITTURA (male)"
echo "### servizio dopo primo avvio"; systemctl is-active data.mount; findmnt /data; journalctl -u tensorfold -b --no-pager | tail -4 | cut -c1-200
echo "### binario"; stat -c '%a %U %n' /opt/tensorfold/bin/tensorfold-native; /opt/tensorfold/bin/tensorfold-native --version
echo "### avvio del servizio senza GPU: deve fallire per la GPU, non per exec/permessi"; sudo systemctl reset-failed tensorfold; sudo systemctl start tensorfold --no-block; sleep 20; journalctl -u tensorfold -b --no-pager | tail -6 | cut -c1-220
