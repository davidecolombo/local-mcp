#!/bin/bash
# Diagnosi della velocita' di decode sull'appliance (da lanciare SULL'APPLIANCE: ssh aibox 'bash -s' < scripts/diagnose-decode.sh).
#
# Perche': il benchmark dal portatile (parole casuali, streaming) dava 127-159 tok/s contro 165-230 del riferimento Windows/Docker.
# Il confronto non era alla pari. Questo script:
#   1) fotografa CPU/GPU/PCIe/clock/limiti (sola lettura);
#   2) ripete il benchmark del riferimento (scripts/bench.ps1 di TensorFold: stessi prompt, non-streaming, decode letto dal server)
#      con la configurazione ATTUALE del sistema;
#   3) con --perf: ripete con governor CPU "performance" (solo in memoria, ripristinato alla fine);
#   4) con --random: aggiunge un prompt di parole casuali, per mostrare quanto il decode dipende dal testo (accettazione MTP).
# Non modifica file ne' servizi; l'unico cambiamento (con --perf) e' nei registri cpufreq, ripristinati all'uscita (o al riavvio).
#
# Uso:  bash diagnose-decode.sh [--perf] [--random] [--runs N] [--tokens N]
#       URL=http://192.168.0.2:8090 bash diagnose-decode.sh   (da un altro host: salta le parti locali di sistema)
set -u
PERF=0; RANDOMP=0; RUNS=3; MAXTOK=128
while [ $# -gt 0 ]; do case "$1" in
  --perf) PERF=1;; --random) RANDOMP=1;; --runs) RUNS=$2; shift;; --tokens) MAXTOK=$2; shift;;
  *) echo "opzione sconosciuta: $1"; exit 2;; esac; shift; done
[ -r /etc/aibox/aibox.env ] && . /etc/aibox/aibox.env
BASE=${URL:-http://127.0.0.1:${AIBOX_PORT:-8090}}
MODEL=${AIBOX_MODEL_NAME:-gemma12b}
LOCAL=1; [ -n "${URL:-}" ] && LOCAL=0
OUT=${OUT:-/var/tmp/decode-diag-$(date +%Y%m%d-%H%M%S)}; mkdir -p "$OUT"
for t in curl jq bc; do command -v $t >/dev/null || { echo "manca $t"; exit 1; }; done
hr() { printf '\n== %s ==\n' "$*"; }

snapshot() {
  hr "Sistema ($1)"
  echo "kernel: $(uname -r)   cpu: $(lscpu | sed -n 's/^Model name: *//p')"
  d=/sys/devices/system/cpu/cpu0/cpufreq
  if [ -d $d ]; then
    echo "driver cpufreq: $(cat $d/scaling_driver)   governor: $(cat $d/scaling_governor)   epp: $(cat $d/energy_performance_preference 2>/dev/null || echo n/d)"
    echo "freq min/max consentite (MHz): $(( $(cat $d/scaling_min_freq)/1000 )) / $(( $(cat $d/scaling_max_freq)/1000 ))"
    echo "governor diversi tra i core: $(cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor | sort | uniq -c | tr '\n' ' ')"
  else echo "cpufreq non esposto (nessun driver)"; fi
  [ -r /sys/devices/system/cpu/intel_pstate/no_turbo ] && echo "intel_pstate no_turbo=$(cat /sys/devices/system/cpu/intel_pstate/no_turbo) status=$(cat /sys/devices/system/cpu/intel_pstate/status)"
  echo "cmdline: $(cat /proc/cmdline)"
  hr "GPU ($1)"
  nvidia-smi --query-gpu=name,driver_version,pstate,persistence_mode,clocks.sm,clocks.max.sm,clocks.mem,clocks.max.mem,power.draw,power.limit,power.max_limit,temperature.gpu,memory.used --format=csv
  nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv
  nvidia-smi -q -d PERFORMANCE | sed -n '/Clocks Event Reasons\|Clocks Throttle Reasons/,/Sparse\|Sync Boost\|$^/p' | head -14
  echo "GPU PCI (LnkSta atteso: 16GT/s x16, o x8 secondo lo slot):"
  lspci -vv -d 10de: 2>/dev/null | grep -E "LnkCap:|LnkSta:" | head -2
}

# --- prompt identici a bench.ps1 ------------------------------------------------
new_prompt() { # $1 = parole
  if [ "$1" -le 10 ]; then printf 'Rispondi in italiano: spiega brevemente cosa sai fare.'; return; fi
  # bench.ps1 conta (-split '\s+').Count che include la stringa vuota finale: 21 parole/paragrafo + 1
  k=0; n=1; body=""
  while [ $n -lt "$1" ]; do
    body+="Paragrafo $k. Il sistema registra la temperatura, la pressione e l'umidita ogni minuto e salva i dati in un archivio locale. "
    k=$((k+1)); n=$((n+21))
  done
  printf 'Leggi il testo seguente e riassumilo in due frasi.\n\n%s' "$body"
}
random_prompt() { # parole casuali (come il benchmark dal portatile): accettazione MTP bassa
  local w=$1 i s="Leggi il testo seguente e riassumilo in due frasi.\n\n"
  # 500 "parole" casuali di 3-8 lettere (nessun dizionario necessario)
  dict=($(for i in $(seq 1 500); do head -c 12 /dev/urandom | base64 | tr -dc a-z | cut -c1-$((3 + RANDOM % 6)); echo; done))
  for ((i=0;i<w;i++)); do s+="${dict[RANDOM % ${#dict[@]}]} "; done
  printf '%b' "$s"
}

one() { # $1 = prompt  -> riga: prompt_tokens ttft prefill_tps decode_tps gen wall
  local p="[run $(head -c4 /dev/urandom | od -An -tx1 | tr -d ' \n')] $1" t0 t1 r
  local body; body=$(jq -n --arg m "$MODEL" --arg p "$p" --argjson n "$MAXTOK" \
    '{model:$m,messages:[{role:"user",content:$p}],max_tokens:$n,temperature:0}')
  t0=$(date +%s.%N)
  r=$(curl -fsS -m 900 "$BASE/v1/chat/completions" -H 'Content-Type: application/json' -d "$body") || { echo "ERR"; return; }
  t1=$(date +%s.%N)
  echo "$r" | jq -r --arg w "$(echo "$t1 - $t0" | bc -l)" \
    '[.usage.prompt_tokens, (.tensorfold.time_to_first_token // 0), (if (.tensorfold.prefill_seconds // 0)>0 then (.usage.prompt_tokens/.tensorfold.prefill_seconds) else 0 end), (.tensorfold.tokens_per_second // 0), .usage.completion_tokens, ($w|tonumber)] | @tsv'
}

sampler_start() { # campiona clock GPU/CPU durante una richiesta
  ( while :; do
      g=$(nvidia-smi --query-gpu=clocks.sm,power.draw,pstate,clocks_event_reasons.active --format=csv,noheader,nounits 2>/dev/null)
      c=$(cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq 2>/dev/null | sort -n | tail -1)
      echo "$g, cpu_max_khz=${c:-0}"; sleep 0.4
    done > "$OUT/sampler.$1.txt" ) & SAMP=$!
}
sampler_stop() { kill $SAMP 2>/dev/null; wait $SAMP 2>/dev/null
  awk -F', ' -v tag="$1" 'NF>=4 {n++; sm+=$1; w+=$2; split($5,a,"="); cpu+=a[2]/1000; if($1>smax)smax=$1; r[$4]++}
    END{ if(n){ printf "  [%s] campioni %d: clock GPU medio %.0f MHz (max %d), potenza media %.0f W, CPU max-core medio %.0f MHz, motivi throttling: ", tag,n,sm/n,smax,w/n,cpu/n; for(k in r) printf "%s(x%d) ",k,r[k]; print "" } }' "$OUT/sampler.$1.txt"; }

bench() { # $1 = etichetta
  local label=$1 csv="$OUT/$1.csv" w i res
  echo "label,words,run,prompt_tokens,ttft_s,prefill_tps,decode_tps,gen_tokens,wall_s" > "$csv"
  hr "Benchmark '$label' (identico a bench.ps1: $MAXTOK token, temperature 0, $RUNS ripetizioni)"
  one "$(new_prompt 8)" >/dev/null   # warm-up
  local sets="8 400 1800"; [ $RANDOMP = 1 ] && sets="$sets R400"
  for w in $sets; do
    if [ "${w#R}" != "$w" ]; then P=$(random_prompt "${w#R}"); else P=$(new_prompt "$w"); fi
    [ "$LOCAL" = 1 ] && [ "$w" = 1800 ] && sampler_start "$label"
    for i in $(seq 1 $RUNS); do
      res=$(one "$P")
      if [ "$res" = ERR ]; then echo "  richiesta fallita"; continue; fi
      echo "$label,$w,$i,$(echo "$res" | tr '\t' ',')" >> "$csv"
      printf '  parole %-5s run %s: prompt %5s tok  TTFT %6.3fs  prefill %7.1f tok/s  decode %6.1f tok/s (%s token)\n' \
        "$w" "$i" $(echo "$res" | awk '{printf "%s %s %s %s %s",$1,$2,$3,$4,$5}')
    done
    [ "$LOCAL" = 1 ] && [ "$w" = 1800 ] && sampler_stop "$label"
  done
  echo "  medie decode per gruppo:"
  awk -F, 'NR>1{s[$2]+=$7; n[$2]++} END{for(k in s) printf "    parole %-5s decode medio %.1f tok/s\n", k, s[k]/n[k]}' "$csv" | sort
}

# --- esecuzione -------------------------------------------------------------------
echo "Diagnosi decode  $(date -Is)   server $BASE   modello $MODEL   output in $OUT"
curl -fsS -m 5 "$BASE/health" >/dev/null || { echo "Server non raggiungibile su $BASE"; exit 1; }
[ "$LOCAL" = 1 ] && snapshot "prima" > "$OUT/snapshot-prima.txt" && cat "$OUT/snapshot-prima.txt"
bench "attuale"

if [ $PERF = 1 ] && [ "$LOCAL" = 1 ]; then
  hr "Prova con governor 'performance' (solo in memoria; ripristino automatico)"
  declare -A OLDG OLDE
  for c in /sys/devices/system/cpu/cpu[0-9]*; do
    OLDG[$c]=$(cat $c/cpufreq/scaling_governor); OLDE[$c]=$(cat $c/cpufreq/energy_performance_preference 2>/dev/null)
  done
  restore() { for c in "${!OLDG[@]}"; do echo "${OLDG[$c]}" | sudo tee $c/cpufreq/scaling_governor >/dev/null
      [ -n "${OLDE[$c]}" ] && echo "${OLDE[$c]}" | sudo tee $c/cpufreq/energy_performance_preference >/dev/null; done
      echo "(governor ripristinati)"; }
  trap restore EXIT
  for c in /sys/devices/system/cpu/cpu[0-9]*; do
    echo performance | sudo tee $c/cpufreq/scaling_governor >/dev/null
    if sudo test -e $c/cpufreq/energy_performance_preference; then
      echo performance | sudo tee $c/cpufreq/energy_performance_preference >/dev/null 2>&1
    fi
  done
  snapshot "performance" | sed -n '1,6p'
  bench "performance"
  echo; echo "Confronto (decode medio, tok/s):"
  for f in attuale performance; do awk -F, -v f=$f 'NR>1{s+=$7;n++} END{printf "  %-12s %.1f\n", f, s/n}' "$OUT/$f.csv"; done
fi

hr "Come leggere il risultato"
cat <<'TXT'
 - decode "attuale" vicino a 165-230 sul prompt standard (8/400/1800 parole): il benchmark dal portatile non era alla pari
   (testo casuale -> meno bozze MTP accettate); nessuna correzione necessaria.
 - parole casuali (R400) molto piu' lente dei prompt ripetitivi: e' l'accettazione MTP, non l'hardware.
 - "performance" nettamente piu' veloce di "attuale": il governor/EPP della CPU limita il lancio dei kernel -> va fissato nell'immagine.
 - clock GPU medio << max, o motivi di throttling diversi da 0x0/0x1: limite di potenza/termico -> vedi `nvidia-smi -q -d PERFORMANCE`.
 - link PCIe sceso (Gen/width correnti < massimi a riposo e sotto carico): problema di slot/BIOS (non modificare da qui).
TXT
echo; echo "File: $OUT/  (snapshot-prima.txt, attuale.csv, performance.csv, sampler.*.txt)"
