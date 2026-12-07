file jawaban `solver.py`

# SOKA Kit — panduan singkat

## Cerita
Kamu dan kelompokmu sedang magang di **DPTSI ITS**, unit yang mengelola **private cloud** kampus. Menjelang akhir
semester, **Departemen Teknologi Informasi** mengirim ratusan **job** sekaligus ke cluster DPTSI: autograder tugas
pemrograman, training model riset, rendering video kuliah, simulasi tugas akhir. Setiap job adalah satu **task**.

Tugasmu membuat **schedule**: setiap task dijalankan di **VM** mana (`assign`), dan urutan ke berapa di antrean VM itu
(`prio`). Kepala DPTSI menilai schedule dari **makespan**, **cost**, **load balance**, dan **SLA** (task yang melewati
**deadline**). Semuanya digabung menjadi satu **fitness**: makin kecil makin bagus. Beberapa instance juga punya
**cost cap**; melewatinya dikenai **penalty**.

Kesulitannya: kamu hanya tahu **estimasi** durasi setiap task. Durasi aktual hanya diketahui **evaluator** (simulator
digital twin cluster DPTSI), dan setiap evaluasi menghabiskan **1 FE** dari **evaluation budget**-mu yang terbatas.
Untuk menaksir secara gratis, gunakan **surrogate**: `problem.surrogate(assign, prio)`.

## Isi paket
- `soka_sdk.py`: SDK resmi. Taruh di folder yang sama dengan programmu.
- `examples/edd_mct.py`: contoh heuristic paling sederhana (0 FE).
- `examples/local_search.py`: contoh hemat budget; kandidat disaring dulu dengan surrogate.
- `judge.py` + `soka/`: local judge yang perilakunya sama dengan server.
- `instances/`: public instance (termasuk durasi aktualnya, khusus untuk local judge).

## Mencoba di laptop
Butuh Python 3.12+ dan numpy (`pip install numpy`).

```bash
python judge.py run examples/local_search.py --instance instances/P-G-T.json
```

Keluarannya: FE terpakai, fitness, rincian metrik, **Quality (Q)** dibanding anchor (random 10 · best heuristic 50 ·
GA 80 · BKS 100), dan **Compliance (K)** (random 0 · best heuristic 50 · paling patuh 100).

## Kerangka program
```python
from soka_sdk import run

def solve(problem, evaluate, rng):
    assign = [0] * problem.n           # task i dijalankan di VM assign[i]
    prio = list(problem.deadline)      # prioritas dalam VM: angka kecil dijalankan lebih dulu (EDD)
    hasil = evaluate([(assign, prio)]) # menghabiskan 1 FE → hasil[0].fitness
    return assign, prio                # schedule final yang dinilai

if __name__ == "__main__":
    run(solve)
```

Atribut `problem`: `n` (jumlah task), `m` (jumlah VM), `est_length` (estimasi panjang task, MI), `deadline`,
`mips` / `pes` / `rate` (kecepatan, jumlah core, tarif per VM), `eligible_vms(i)` (VM yang RAM-nya cukup untuk task i),
`budget` (evaluation budget), `cpu_limit_s` (CPU time limit; bandingkan dengan `time.process_time()`), dan `surrogate(assign, prio)`. `evaluate.remaining` = sisa FE.

## Penilaian (ringkas)
Nilai = 0,60·Quality + 0,10·Consistency + 0,15·Efficiency + 0,15·Compliance.
- CPMK-3 (70%): Quality + Consistency, yaitu kualitas optimasi dengan heuristic/metaheuristic/hybrid.
- CPMK-2 (15%): Efficiency, yaitu pemakaian evaluator/simulator secara efektif (Quality saat budget terpakai 10/25/50%).
- CPMK-1 (15%): Compliance, yaitu pemenuhan deadline (SLA) dan cost cap.

## Aturan
1. Tulis log ke **stderr**: `print("pesan", file=sys.stderr)`. stdout dipakai untuk protokol dengan judge.
2. Setiap schedule yang dikirim ke `evaluate` menghabiskan 1 FE, termasuk schedule yang sama dikirim dua kali.
3. Gunakan `rng` yang diberikan (random seed dari judge) agar hasilmu reproducible.
4. Kalau CPU time limit atau evaluation budget habis, schedule terbaik yang pernah dievaluasi yang dipakai.
5. Tidak ada akses internet; library yang tersedia hanya Python standard library + numpy + scipy.
6. **Jadwal:** Test run sudah boleh sejak contest dibuka. Graded run baru bisa dikirim mulai **Jumat, 4 Desember 2026
   pukul 00:00 WIB**, dan contest ditutup otomatis **11 Desember 2026 pukul 23:59 WIB**.
7. **Aturan top 10:** algoritma milik tim yang sedang berada di top 10 leaderboard gabungan tidak boleh dipakai tim
   lain. Graded run ditolak otomatis bila nama algoritmanya sama atau kodenya ≥ 60% mirip dengan submission tim itu.
   Pengecualian: tim yang lebih dulu memakai algoritma itu (graded run-nya lebih awal) tetap boleh melanjutkannya.

## Kebijakan penggunaan AI
Boleh memakai AI untuk konsep, debug, atau sebagian kode, **asal dinyatakan**.
- Setiap Graded run wajib disertai **Strategy card**: ide algoritma, pemakaian evaluation budget dan surrogate,
  penanganan deadline/cost cap/RAM, dan deklarasi AI.
- Dosen mendapat **pertanyaan ujian lisan** yang dibuat otomatis dari kode, trace run, dan Strategy card
  kelompokmu sendiri. Setiap anggota bisa ditanya.
- Kode dibandingkan antar-kelompok dan dengan jawaban chatbot AI untuk soal ini; mengganti nama variabel tidak
  mengubah hasil pemeriksaan.
- Kode yang tidak bisa dijelaskan, atau deklarasi yang tidak sesuai, dapat membatalkan nilai submission itu.
