By N (each method on the scenes it has; the baselines at N = 10 only on scenes 0 to 4):

| Cylinder count | Method | Trials | Full retrievals | Topples | Avg sweeps | Avg sims | Avg planning time | Avg robot time |
|---|---|---|---|---|---|---|---|---|
| 2 | I-M4M (relaxed), 1 sweep | 50 | 43 (86%; 74% to 93%) | 0 | 0.86 | 1.72 | 4.51 s | 7.1 s |
| 2 | I-M4M (relaxed), 3 sweeps | 50 | 43 (86%; 74% to 93%) | 0 | 0.86 | 1.72 | 4.5 s | 7.1 s |
| 2 | PHIS + fallback (relaxed), 1 sweep | 50 | 48 (96%; 86% to 99%) | 0 | 0.96 | 3.56 | 9.55 s | 7.6 s |
| 2 | PHIS + fallback (relaxed), 3 sweeps | 50 | 48 (96%; 86% to 99%) | 0 | 0.96 | 3.56 | 9.49 s | 7.6 s |
| 2 | PHIS + fallback, no grouping (relaxed), 1 sweep | 50 | 48 (96%; 86% to 99%) | 0 | 0.96 | 3.56 | 9.6 s | 7.6 s |
| 2 | PHIS + fallback, no grouping (relaxed), 3 sweeps | 50 | 48 (96%; 86% to 99%) | 0 | 0.96 | 3.56 | 9.6 s | 7.6 s |
| 2 | combined, first found (relaxed), 1 sweep | 50 | 48 (96%; 86% to 99%) | 0 | 0.96 | 1.92 | 6.61 s | 8.0 s |
| 2 | combined, first found (relaxed), 3 sweeps | 50 | 48 (96%; 86% to 99%) | 0 | 0.96 | 1.92 | 6.61 s | 8.0 s |
| 3 | I-M4M (relaxed), 1 sweep | 50 | 48 (96%; 86% to 99%) | 0 | 0.96 | 2.48 | 7.88 s | 8.4 s |
| 3 | I-M4M (relaxed), 3 sweeps | 50 | 48 (96%; 86% to 99%) | 0 | 1.1 | 2.48 | 7.93 s | 9.2 s |
| 3 | PHIS + fallback (relaxed), 1 sweep | 50 | 49 (98%; 90% to 100%) | 0 | 0.98 | 4.64 | 16.32 s | 8.2 s |
| 3 | PHIS + fallback (relaxed), 3 sweeps | 50 | 49 (98%; 90% to 100%) | 0 | 0.98 | 4.64 | 16.25 s | 8.2 s |
| 3 | PHIS + fallback, no grouping (relaxed), 1 sweep | 50 | 46 (92%; 81% to 97%) | 0 | 0.98 | 3.76 | 12.4 s | 7.9 s |
| 3 | PHIS + fallback, no grouping (relaxed), 3 sweeps | 50 | 49 (98%; 90% to 100%) | 0 | 1.04 | 4.04 | 13.33 s | 8.4 s |
| 3 | combined, first found (relaxed), 1 sweep | 50 | 49 (98%; 90% to 100%) | 0 | 0.98 | 2.16 | 9.23 s | 8.6 s |
| 3 | combined, first found (relaxed), 3 sweeps | 50 | 49 (98%; 90% to 100%) | 0 | 0.98 | 2.16 | 9.23 s | 8.6 s |
| 4 | I-M4M (relaxed), 1 sweep | 50 | 40 (80%; 67% to 89%) | 1 | 0.88 | 2.9 | 9.97 s | 7.4 s |
| 4 | I-M4M (relaxed), 3 sweeps | 50 | 40 (80%; 67% to 89%) | 1 | 1.12 | 2.92 | 10.25 s | 8.8 s |
| 4 | PHIS + fallback (relaxed), 1 sweep | 50 | 45 (90%; 79% to 96%) | 1 | 0.9 | 4.42 | 18.2 s | 7.3 s |
| 4 | PHIS + fallback (relaxed), 3 sweeps | 50 | 45 (90%; 79% to 96%) | 1 | 0.9 | 4.42 | 18.2 s | 7.3 s |
| 4 | PHIS + fallback, no grouping (relaxed), 1 sweep | 50 | 43 (86%; 74% to 93%) | 1 | 0.9 | 3.28 | 11.84 s | 7.1 s |
| 4 | PHIS + fallback, no grouping (relaxed), 3 sweeps | 50 | 45 (90%; 79% to 96%) | 1 | 0.94 | 3.44 | 12.41 s | 7.5 s |
| 4 | combined, first found (relaxed), 1 sweep | 50 | 45 (90%; 79% to 96%) | 1 | 0.92 | 2.22 | 10.48 s | 7.8 s |
| 4 | combined, first found (relaxed), 3 sweeps | 50 | 45 (90%; 79% to 96%) | 1 | 0.92 | 2.22 | 10.51 s | 7.8 s |
| 5 | I-M4M (relaxed), 1 sweep | 50 | 41 (82%; 69% to 90%) | 1 | 0.94 | 4.06 | 14.44 s | 7.5 s |
| 5 | I-M4M (relaxed), 3 sweeps | 50 | 43 (86%; 74% to 93%) | 0 | 1.54 | 4.96 | 18.49 s | 11.5 s |
| 5 | PHIS + fallback (relaxed), 1 sweep | 50 | 45 (90%; 79% to 96%) | 0 | 0.98 | 5.22 | 23.47 s | 7.7 s |
| 5 | PHIS + fallback (relaxed), 3 sweeps | 50 | 47 (94%; 84% to 98%) | 1 | 1.08 | 5.54 | 25.11 s | 8.5 s |
| 5 | PHIS + fallback, no grouping (relaxed), 1 sweep | 50 | 38 (76%; 63% to 86%) | 1 | 0.96 | 3.34 | 12.89 s | 7.1 s |
| 5 | PHIS + fallback, no grouping (relaxed), 3 sweeps | 50 | 46 (92%; 81% to 97%) | 1 | 1.18 | 4.22 | 16.27 s | 9.0 s |
| 5 | combined, first found (relaxed), 1 sweep | 50 | 47 (94%; 84% to 98%) | 1 | 0.98 | 2.8 | 14.45 s | 8.1 s |
| 5 | combined, first found (relaxed), 3 sweeps | 50 | 48 (96%; 86% to 99%) | 0 | 1.02 | 2.92 | 15.13 s | 8.4 s |
| 6 | I-M4M (relaxed), 1 sweep | 50 | 38 (76%; 63% to 86%) | 1 | 0.9 | 4.6 | 18.12 s | 7.3 s |
| 6 | I-M4M (relaxed), 3 sweeps | 50 | 40 (80%; 67% to 89%) | 1 | 1.56 | 4.86 | 19.89 s | 11.9 s |
| 6 | PHIS + fallback (relaxed), 1 sweep | 50 | 40 (80%; 67% to 89%) | 2 | 0.88 | 5.26 | 26.44 s | 7.6 s |
| 6 | PHIS + fallback (relaxed), 3 sweeps | 50 | 43 (86%; 74% to 93%) | 1 | 0.98 | 6.44 | 32.44 s | 8.3 s |
| 6 | PHIS + fallback, no grouping (relaxed), 1 sweep | 50 | 34 (68%; 54% to 79%) | 1 | 0.88 | 3.36 | 14.33 s | 7.0 s |
| 6 | PHIS + fallback, no grouping (relaxed), 3 sweeps | 50 | 43 (86%; 74% to 93%) | 1 | 1.14 | 5.14 | 22.4 s | 9.1 s |
| 6 | combined, first found (relaxed), 1 sweep | 50 | 42 (84%; 72% to 92%) | 3 | 0.9 | 2.92 | 16.4 s | 8.2 s |
| 6 | combined, first found (relaxed), 3 sweeps | 50 | 45 (90%; 79% to 96%) | 1 | 0.96 | 3.18 | 17.76 s | 8.7 s |
| 8 | I-M4M (relaxed), 1 sweep | 50 | 27 (54%; 40% to 67%) | 3 | 0.68 | 4.16 | 20.28 s | 5.2 s |
| 8 | I-M4M (relaxed), 3 sweeps | 50 | 31 (62%; 48% to 74%) | 2 | 1.34 | 5.88 | 28.73 s | 9.5 s |
| 8 | PHIS + fallback (relaxed), 1 sweep | 50 | 36 (72%; 58% to 82%) | 0 | 0.96 | 6.06 | 37.8 s | 8.5 s |
| 8 | PHIS + fallback (relaxed), 3 sweeps | 50 | 44 (88%; 76% to 94%) | 0 | 1.22 | 8.28 | 50.83 s | 10.8 s |
| 8 | PHIS + fallback, no grouping (relaxed), 1 sweep | 50 | 27 (54%; 40% to 67%) | 1 | 0.92 | 3.48 | 17.28 s | 7.2 s |
| 8 | PHIS + fallback, no grouping (relaxed), 3 sweeps | 50 | 43 (86%; 74% to 93%) | 0 | 1.34 | 5.56 | 27.91 s | 10.8 s |
| 8 | combined, first found (relaxed), 1 sweep | 50 | 39 (78%; 65% to 87%) | 0 | 0.98 | 3.92 | 26.53 s | 8.4 s |
| 8 | combined, first found (relaxed), 3 sweeps | 50 | 44 (88%; 76% to 94%) | 0 | 1.2 | 5.08 | 34.63 s | 10.3 s |
| 10 | I-M4M (relaxed), 1 sweep | 5 | 2 (40%; 12% to 77%) | 0 | 0.8 | 6.2 | 28.68 s | 5.7 s |
| 10 | I-M4M (relaxed), 3 sweeps | 5 | 3 (60%; 23% to 88%) | 0 | 2.2 | 9.6 | 49.24 s | 15.3 s |
| 10 | PHIS + fallback (relaxed), 1 sweep | 5 | 3 (60%; 23% to 88%) | 0 | 0.8 | 6.2 | 38.22 s | 5.9 s |
| 10 | PHIS + fallback (relaxed), 3 sweeps | 5 | 4 (80%; 38% to 96%) | 0 | 1.0 | 8.6 | 55.77 s | 7.4 s |
| 10 | PHIS + fallback, no grouping (relaxed), 1 sweep | 5 | 2 (40%; 12% to 77%) | 0 | 0.8 | 3.2 | 17.37 s | 5.6 s |
| 10 | PHIS + fallback, no grouping (relaxed), 3 sweeps | 5 | 4 (80%; 38% to 96%) | 0 | 1.2 | 6.2 | 33.94 s | 9.2 s |
| 10 | combined, first found (relaxed), 1 sweep | 50 | 28 (56%; 42% to 69%) | 1 | 0.94 | 4.22 | 32.76 s | 7.6 s |
| 10 | combined, first found (relaxed), 3 sweeps | 50 | 43 (86%; 74% to 93%) | 0 | 1.3 | 5.4 | 43.22 s | 10.6 s |
| all | I-M4M (relaxed), 1 sweep | 305 | 239 (78%; 73% to 83%) | 6 | 0.87 | 3.37 | 12.8 s | 7.1 s |
| all | I-M4M (relaxed), 3 sweeps | 305 | 248 (81%; 77% to 85%) | 4 | 1.27 | 3.9 | 15.53 s | 9.8 s |
| all | PHIS + fallback (relaxed), 1 sweep | 305 | 266 (87%; 83% to 90%) | 3 | 0.94 | 4.88 | 22.23 s | 7.8 s |
| all | PHIS + fallback (relaxed), 3 sweeps | 305 | 280 (92%; 88% to 94%) | 3 | 1.02 | 5.53 | 25.88 s | 8.4 s |
| all | PHIS + fallback, no grouping (relaxed), 1 sweep | 305 | 238 (78%; 73% to 82%) | 4 | 0.93 | 3.46 | 13.13 s | 7.3 s |
| all | PHIS + fallback, no grouping (relaxed), 3 sweeps | 305 | 278 (91%; 87% to 94%) | 3 | 1.1 | 4.36 | 17.26 s | 8.7 s |
| all | combined, first found (relaxed), 1 sweep | 350 | 298 (85%; 81% to 88%) | 6 | 0.95 | 2.88 | 16.64 s | 8.1 s |
| all | combined, first found (relaxed), 3 sweeps | 350 | 322 (92%; 89% to 94%) | 2 | 1.05 | 3.27 | 19.58 s | 8.9 s |

All N and by difficulty, on the scenes every method has:

| Cylinder count | Method | Trials | Full retrievals | Topples | Avg sweeps | Avg sims | Avg planning time | Avg robot time |
|---|---|---|---|---|---|---|---|---|
| all | I-M4M (relaxed), 1 sweep | 305 | 239 (78%; 73% to 83%) | 6 | 0.87 | 3.37 | 12.8 s | 7.1 s |
| all | I-M4M (relaxed), 3 sweeps | 305 | 248 (81%; 77% to 85%) | 4 | 1.27 | 3.9 | 15.53 s | 9.8 s |
| all | PHIS + fallback (relaxed), 1 sweep | 305 | 266 (87%; 83% to 90%) | 3 | 0.94 | 4.88 | 22.23 s | 7.8 s |
| all | PHIS + fallback (relaxed), 3 sweeps | 305 | 280 (92%; 88% to 94%) | 3 | 1.02 | 5.53 | 25.88 s | 8.4 s |
| all | PHIS + fallback, no grouping (relaxed), 1 sweep | 305 | 238 (78%; 73% to 82%) | 4 | 0.93 | 3.46 | 13.13 s | 7.3 s |
| all | PHIS + fallback, no grouping (relaxed), 3 sweeps | 305 | 278 (91%; 87% to 94%) | 3 | 1.1 | 4.36 | 17.26 s | 8.7 s |
| all | combined, first found (relaxed), 1 sweep | 305 | 273 (90%; 86% to 92%) | 5 | 0.95 | 2.66 | 14.1 s | 8.1 s |
| all | combined, first found (relaxed), 3 sweeps | 305 | 283 (93%; 89% to 95%) | 2 | 1.01 | 2.93 | 15.88 s | 8.6 s |

| Difficulty | Method | Trials | Full retrievals | Topples | Avg sweeps | Avg sims | Avg planning time | Avg robot time |
|---|---|---|---|---|---|---|---|---|
| easy | I-M4M (relaxed), 1 sweep | 138 | 116 (84%; 77% to 89%) | 1 | 0.88 | 2.09 | 6.73 s | 7.3 s |
| easy | I-M4M (relaxed), 3 sweeps | 138 | 116 (84%; 77% to 89%) | 1 | 0.99 | 2.2 | 7.27 s | 7.9 s |
| easy | PHIS + fallback (relaxed), 1 sweep | 138 | 128 (93%; 87% to 96%) | 1 | 0.93 | 3.43 | 11.42 s | 7.4 s |
| easy | PHIS + fallback (relaxed), 3 sweeps | 138 | 128 (93%; 87% to 96%) | 1 | 0.93 | 3.43 | 11.4 s | 7.4 s |
| easy | PHIS + fallback, no grouping (relaxed), 1 sweep | 138 | 128 (93%; 87% to 96%) | 1 | 0.93 | 3.43 | 11.28 s | 7.4 s |
| easy | PHIS + fallback, no grouping (relaxed), 3 sweeps | 138 | 128 (93%; 87% to 96%) | 1 | 0.93 | 3.43 | 11.28 s | 7.4 s |
| easy | combined, first found (relaxed), 1 sweep | 138 | 129 (94%; 88% to 96%) | 1 | 0.93 | 1.88 | 7.65 s | 7.9 s |
| easy | combined, first found (relaxed), 3 sweeps | 138 | 129 (94%; 88% to 96%) | 1 | 0.93 | 1.88 | 7.65 s | 7.9 s |
| medium | I-M4M (relaxed), 1 sweep | 100 | 77 (77%; 68% to 84%) | 2 | 0.92 | 3.95 | 14.86 s | 7.5 s |
| medium | I-M4M (relaxed), 3 sweeps | 100 | 82 (82%; 73% to 88%) | 1 | 1.48 | 4.92 | 19.61 s | 11.3 s |
| medium | PHIS + fallback (relaxed), 1 sweep | 100 | 91 (91%; 84% to 95%) | 1 | 0.93 | 5.72 | 26.26 s | 7.9 s |
| medium | PHIS + fallback (relaxed), 3 sweeps | 100 | 92 (92%; 85% to 96%) | 1 | 0.94 | 5.74 | 26.32 s | 7.9 s |
| medium | PHIS + fallback, no grouping (relaxed), 1 sweep | 100 | 74 (74%; 65% to 82%) | 1 | 0.9 | 3.35 | 13.37 s | 6.9 s |
| medium | PHIS + fallback, no grouping (relaxed), 3 sweeps | 100 | 90 (90%; 83% to 94%) | 1 | 1.06 | 4.14 | 16.66 s | 8.3 s |
| medium | combined, first found (relaxed), 1 sweep | 100 | 92 (92%; 85% to 96%) | 1 | 0.95 | 2.7 | 14.48 s | 8.2 s |
| medium | combined, first found (relaxed), 3 sweeps | 100 | 92 (92%; 85% to 96%) | 1 | 0.96 | 2.72 | 14.65 s | 8.3 s |
| hard | I-M4M (relaxed), 1 sweep | 67 | 46 (69%; 57% to 78%) | 3 | 0.78 | 5.12 | 22.22 s | 6.2 s |
| hard | I-M4M (relaxed), 3 sweeps | 67 | 50 (75%; 63% to 84%) | 2 | 1.54 | 5.87 | 26.44 s | 11.3 s |
| hard | PHIS + fallback (relaxed), 1 sweep | 67 | 47 (70%; 58% to 80%) | 1 | 0.99 | 6.61 | 38.48 s | 8.4 s |
| hard | PHIS + fallback (relaxed), 3 sweeps | 67 | 60 (90%; 80% to 95%) | 1 | 1.33 | 9.54 | 55.07 s | 11.3 s |
| hard | PHIS + fallback, no grouping (relaxed), 1 sweep | 67 | 36 (54%; 42% to 65%) | 2 | 0.99 | 3.67 | 16.57 s | 7.6 s |
| hard | PHIS + fallback, no grouping (relaxed), 3 sweeps | 67 | 60 (90%; 80% to 95%) | 1 | 1.52 | 6.58 | 30.47 s | 12.1 s |
| hard | combined, first found (relaxed), 1 sweep | 67 | 52 (78%; 66% to 86%) | 3 | 0.99 | 4.21 | 26.79 s | 8.6 s |
| hard | combined, first found (relaxed), 3 sweeps | 67 | 62 (92%; 84% to 97%) | 0 | 1.22 | 5.39 | 34.66 s | 10.6 s |

Held out (scenes 5 and up), on the scenes every method has:

| Cylinder count | Method | Trials | Full retrievals | Topples | Avg sweeps | Avg sims | Avg planning time | Avg robot time |
|---|---|---|---|---|---|---|---|---|
| all | I-M4M (relaxed), 1 sweep | 270 | 213 (79%; 74% to 83%) | 6 | 0.87 | 3.27 | 12.37 s | 7.1 s |
| all | I-M4M (relaxed), 3 sweeps | 270 | 219 (81%; 76% to 85%) | 4 | 1.24 | 3.81 | 15.02 s | 9.6 s |
| all | PHIS + fallback (relaxed), 1 sweep | 270 | 237 (88%; 83% to 91%) | 3 | 0.94 | 4.82 | 21.77 s | 7.8 s |
| all | PHIS + fallback (relaxed), 3 sweeps | 270 | 248 (92%; 88% to 95%) | 3 | 1.02 | 5.41 | 25.14 s | 8.5 s |
| all | PHIS + fallback, no grouping (relaxed), 1 sweep | 270 | 214 (79%; 74% to 84%) | 4 | 0.93 | 3.46 | 12.99 s | 7.3 s |
| all | PHIS + fallback, no grouping (relaxed), 3 sweeps | 270 | 246 (91%; 87% to 94%) | 3 | 1.1 | 4.26 | 16.57 s | 8.7 s |
| all | combined, first found (relaxed), 1 sweep | 270 | 243 (90%; 86% to 93%) | 5 | 0.96 | 2.63 | 13.88 s | 8.2 s |
| all | combined, first found (relaxed), 3 sweeps | 270 | 251 (93%; 89% to 95%) | 2 | 1.01 | 2.9 | 15.6 s | 8.6 s |

| Difficulty | Method | Trials | Full retrievals | Topples | Avg sweeps | Avg sims | Avg planning time | Avg robot time |
|---|---|---|---|---|---|---|---|---|
| easy | I-M4M (relaxed), 1 sweep | 126 | 105 (83%; 76% to 89%) | 1 | 0.87 | 2.12 | 6.86 s | 7.3 s |
| easy | I-M4M (relaxed), 3 sweeps | 126 | 105 (83%; 76% to 89%) | 1 | 0.99 | 2.24 | 7.46 s | 8.0 s |
| easy | PHIS + fallback (relaxed), 1 sweep | 126 | 117 (93%; 87% to 96%) | 1 | 0.93 | 3.44 | 11.48 s | 7.4 s |
| easy | PHIS + fallback (relaxed), 3 sweeps | 126 | 117 (93%; 87% to 96%) | 1 | 0.93 | 3.44 | 11.48 s | 7.4 s |
| easy | PHIS + fallback, no grouping (relaxed), 1 sweep | 126 | 117 (93%; 87% to 96%) | 1 | 0.93 | 3.44 | 11.25 s | 7.4 s |
| easy | PHIS + fallback, no grouping (relaxed), 3 sweeps | 126 | 117 (93%; 87% to 96%) | 1 | 0.93 | 3.44 | 11.25 s | 7.4 s |
| easy | combined, first found (relaxed), 1 sweep | 126 | 118 (94%; 88% to 97%) | 1 | 0.94 | 1.89 | 7.75 s | 7.9 s |
| easy | combined, first found (relaxed), 3 sweeps | 126 | 118 (94%; 88% to 97%) | 1 | 0.94 | 1.89 | 7.75 s | 7.9 s |
| medium | I-M4M (relaxed), 1 sweep | 88 | 68 (77%; 68% to 85%) | 2 | 0.92 | 3.89 | 14.69 s | 7.4 s |
| medium | I-M4M (relaxed), 3 sweeps | 88 | 72 (82%; 72% to 88%) | 1 | 1.45 | 4.99 | 19.94 s | 11.2 s |
| medium | PHIS + fallback (relaxed), 1 sweep | 88 | 80 (91%; 83% to 95%) | 1 | 0.93 | 5.67 | 26.08 s | 7.9 s |
| medium | PHIS + fallback (relaxed), 3 sweeps | 88 | 81 (92%; 84% to 96%) | 1 | 0.94 | 5.69 | 26.18 s | 8.0 s |
| medium | PHIS + fallback, no grouping (relaxed), 1 sweep | 88 | 64 (73%; 63% to 81%) | 1 | 0.9 | 3.33 | 13.16 s | 6.9 s |
| medium | PHIS + fallback, no grouping (relaxed), 3 sweeps | 88 | 79 (90%; 82% to 94%) | 1 | 1.07 | 4.15 | 16.61 s | 8.4 s |
| medium | combined, first found (relaxed), 1 sweep | 88 | 81 (92%; 84% to 96%) | 1 | 0.95 | 2.7 | 14.59 s | 8.2 s |
| medium | combined, first found (relaxed), 3 sweeps | 88 | 81 (92%; 84% to 96%) | 1 | 0.97 | 2.73 | 14.78 s | 8.3 s |
| hard | I-M4M (relaxed), 1 sweep | 56 | 40 (71%; 58% to 82%) | 3 | 0.77 | 4.91 | 21.15 s | 6.3 s |
| hard | I-M4M (relaxed), 3 sweeps | 56 | 42 (75%; 62% to 84%) | 2 | 1.48 | 5.5 | 24.31 s | 10.7 s |
| hard | PHIS + fallback (relaxed), 1 sweep | 56 | 40 (71%; 58% to 82%) | 1 | 1.0 | 6.59 | 38.13 s | 8.5 s |
| hard | PHIS + fallback (relaxed), 3 sweeps | 56 | 50 (89%; 78% to 95%) | 1 | 1.36 | 9.43 | 54.22 s | 11.5 s |
| hard | PHIS + fallback, no grouping (relaxed), 1 sweep | 56 | 33 (59%; 46% to 71%) | 2 | 1.0 | 3.7 | 16.63 s | 7.9 s |
| hard | PHIS + fallback, no grouping (relaxed), 3 sweeps | 56 | 50 (89%; 78% to 95%) | 1 | 1.52 | 6.27 | 28.5 s | 12.1 s |
| hard | combined, first found (relaxed), 1 sweep | 56 | 44 (79%; 66% to 87%) | 3 | 1.0 | 4.2 | 26.55 s | 8.7 s |
| hard | combined, first found (relaxed), 3 sweeps | 56 | 52 (93%; 83% to 97%) | 0 | 1.25 | 5.45 | 34.56 s | 10.8 s |

The combined planner on every scene, by difficulty, and held out:

| Difficulty | Method | Trials | Full retrievals | Topples | Avg sweeps | Avg sims | Avg planning time | Avg robot time |
|---|---|---|---|---|---|---|---|---|
| easy | combined, first found (relaxed), 1 sweep | 139 | 130 (94%; 88% to 97%) | 1 | 0.94 | 1.88 | 7.69 s | 7.9 s |
| easy | combined, first found (relaxed), 3 sweeps | 139 | 130 (94%; 88% to 97%) | 1 | 0.94 | 1.88 | 7.69 s | 7.9 s |
| medium | combined, first found (relaxed), 1 sweep | 106 | 97 (92%; 85% to 96%) | 1 | 0.95 | 2.73 | 14.96 s | 8.2 s |
| medium | combined, first found (relaxed), 3 sweeps | 106 | 97 (92%; 85% to 96%) | 1 | 0.96 | 2.75 | 15.14 s | 8.3 s |
| hard | combined, first found (relaxed), 1 sweep | 105 | 71 (68%; 58% to 76%) | 4 | 0.97 | 4.35 | 30.18 s | 8.3 s |
| hard | combined, first found (relaxed), 3 sweeps | 105 | 95 (90%; 83% to 95%) | 0 | 1.29 | 5.63 | 39.81 s | 10.9 s |

| Cylinder count | Method | Trials | Full retrievals | Topples | Avg sweeps | Avg sims | Avg planning time | Avg robot time |
|---|---|---|---|---|---|---|---|---|
| 2 | combined, first found (relaxed), 1 sweep | 45 | 43 (96%; 85% to 99%) | 0 | 0.96 | 1.91 | 6.68 s | 8.0 s |
| 2 | combined, first found (relaxed), 3 sweeps | 45 | 43 (96%; 85% to 99%) | 0 | 0.96 | 1.91 | 6.68 s | 8.0 s |
| 3 | combined, first found (relaxed), 1 sweep | 45 | 45 (100%; 92% to 100%) | 0 | 1.0 | 2.22 | 9.48 s | 8.7 s |
| 3 | combined, first found (relaxed), 3 sweeps | 45 | 45 (100%; 92% to 100%) | 0 | 1.0 | 2.22 | 9.48 s | 8.7 s |
| 4 | combined, first found (relaxed), 1 sweep | 45 | 40 (89%; 76% to 95%) | 1 | 0.91 | 2.24 | 10.6 s | 7.7 s |
| 4 | combined, first found (relaxed), 3 sweeps | 45 | 40 (89%; 76% to 95%) | 1 | 0.91 | 2.24 | 10.63 s | 7.7 s |
| 5 | combined, first found (relaxed), 1 sweep | 45 | 42 (93%; 82% to 98%) | 1 | 0.98 | 2.84 | 14.84 s | 8.1 s |
| 5 | combined, first found (relaxed), 3 sweeps | 45 | 43 (96%; 85% to 99%) | 0 | 1.02 | 2.98 | 15.59 s | 8.4 s |
| 6 | combined, first found (relaxed), 1 sweep | 45 | 38 (84%; 71% to 92%) | 3 | 0.91 | 2.8 | 15.97 s | 8.2 s |
| 6 | combined, first found (relaxed), 3 sweeps | 45 | 41 (91%; 79% to 96%) | 1 | 0.98 | 3.09 | 17.48 s | 8.8 s |
| 8 | combined, first found (relaxed), 1 sweep | 45 | 35 (78%; 64% to 88%) | 0 | 0.98 | 3.78 | 25.71 s | 8.3 s |
| 8 | combined, first found (relaxed), 3 sweeps | 45 | 39 (87%; 74% to 94%) | 0 | 1.2 | 4.96 | 33.76 s | 10.2 s |
| 10 | combined, first found (relaxed), 1 sweep | 45 | 25 (56%; 41% to 69%) | 1 | 0.96 | 4.36 | 33.86 s | 7.8 s |
| 10 | combined, first found (relaxed), 3 sweeps | 45 | 39 (87%; 74% to 94%) | 0 | 1.33 | 5.58 | 44.7 s | 10.9 s |
| all | combined, first found (relaxed), 1 sweep | 315 | 268 (85%; 81% to 89%) | 6 | 0.96 | 2.88 | 16.73 s | 8.1 s |
| all | combined, first found (relaxed), 3 sweeps | 315 | 290 (92%; 88% to 95%) | 2 | 1.06 | 3.28 | 19.76 s | 9.0 s |

| Method | Trials | Sweeps run | Avg group size | Sweeps pushing a group of 2+ | Sweeps that moved 2+ blockers | Fallback sweeps |
|---|---|---|---|---|---|---|
| I-M4M (relaxed), 1 sweep | 305 | 238 | 1.0 | 0 | 80 (34%) | 0 |
| I-M4M (relaxed), 3 sweeps | 305 | 347 | 1.0 | 0 | 91 (26%) | 0 |
| PHIS + fallback (relaxed), 1 sweep | 305 | 287 | 1.16 | 36 | 86 (30%) | 131 |
| PHIS + fallback (relaxed), 3 sweeps | 305 | 311 | 1.16 | 40 | 96 (31%) | 147 |
| PHIS + fallback, no grouping (relaxed), 1 sweep | 305 | 284 | 1.0 | 0 | 60 (21%) | 36 |
| PHIS + fallback, no grouping (relaxed), 3 sweeps | 305 | 336 | 1.0 | 0 | 78 (23%) | 50 |
| combined, first found (relaxed), 1 sweep | 350 | 333 | 1.23 | 60 | 127 (38%) | 63 |
| combined, first found (relaxed), 3 sweeps | 350 | 367 | 1.23 | 68 | 143 (39%) | 81 |

| Method | Successes | Used a group-CBS sweep | Group-CBS sweeps run | Avg group size | Groups of 2+ | CBS calls | CBS no solution |
|---|---|---|---|---|---|---|---|
| combined, first found (relaxed), 1 sweep | 298 | 231 (78%) | 237 | 1.12 | 28 | 350 | 47 (13%) |
| combined, first found (relaxed), 3 sweeps | 322 | 235 (73%) | 240 | 1.12 | 28 | 409 | 91 (22%) |
