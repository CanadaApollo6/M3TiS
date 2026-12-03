# Flash-Next whole-model parity on RTX 3090

On the local EXL3 2.68 bpw checkpoint, the six fixtures contain 379 teacher-forced positions. Greedy agreement was 377/379 (99.472%) and top-ten expert-set agreement was 180159/181920 (99.032%). The isolated LM head matched 112/112 greedy IDs on the three smoke2 prompts. These are aggregate rates. The tables give each prompt separately.

On the RTX 3090, all monitored runs stayed at or below 9,487 MiB total device memory and 63 °C. The longest monitored invocation took approximately 113 seconds, including compilation. The full regression commands and measurements are below.

## Isolated modules

Each module received the preceding frozen exllamav3 output. Modules 0, 1, 3, 51 and 52 have no router. Each cell gives maximum absolute error / relative L2 / cosine, then matching expert IDs / possible IDs for MoE blocks. Relative L2 divides by the reference norm. The metrics span all stream dimensions, positions and, for the head, all 248,320 vocabulary logits. The supplemental full-head oracle supplies the first 30 rows of smoke2/p2 omitted by its frozen tail.

Worst isolated relative L2 was 0.00452582 on smoke2/p0, module 47. Overall isolated routing was 53719/53760 (99.924%).

| Module | Operation | p0 · 28 positions | p1 · 22 positions | p2 · 62 positions |
| --- | --- | --- | --- | --- |
| 0 | Embedding | 0.00000003 / 0.00000019 / 1.00000000 | 0.00000003 / 0.00000025 / 1.00000000 | 0.00000003 / 0.00000021 / 1.00000000 |
| 1 | Expand | 0.00000000 / 0.00000000 / 1.00000000 | 0.00000000 / 0.00000000 / 1.00000000 | 0.00000000 / 0.00000000 / 1.00000000 |
| 2 | L0 DeltaNet | 0.00394017 / 0.00260580 / 0.99999666 / 280/280 | 0.00270891 / 0.00265287 / 0.99999653 / 220/220 | 0.00446329 / 0.00373739 / 0.99999302 / 619/620 |
| 3 | PLE | 0.00026608 / 0.00029552 / 0.99999996 | 0.00066370 / 0.00029896 / 0.99999996 | 0.00037435 / 0.00035245 / 0.99999994 |
| 4 | L1 DeltaNet | 0.00141847 / 0.00137035 / 0.99999908 / 280/280 | 0.00099668 / 0.00161284 / 0.99999874 / 220/220 | 0.00200215 / 0.00184604 / 0.99999830 / 619/620 |
| 5 | L2 DeltaNet | 0.00735218 / 0.00259569 / 0.99999664 / 279/280 | 0.00263244 / 0.00067846 / 0.99999981 / 220/220 | 0.00285232 / 0.00109496 / 0.99999941 / 620/620 |
| 6 | L3 attention | 0.00216055 / 0.00041763 / 0.99999991 / 280/280 | 0.00216389 / 0.00107005 / 0.99999943 / 219/220 | 0.00358026 / 0.00136001 / 0.99999908 / 619/620 |
| 7 | L4 DeltaNet | 0.00476167 / 0.00097310 / 0.99999954 / 280/280 | 0.00388455 / 0.00064603 / 0.99999985 / 220/220 | 0.00535190 / 0.00098229 / 0.99999952 / 620/620 |
| 8 | L5 DeltaNet | 0.00354422 / 0.00084806 / 0.99999964 / 279/280 | 0.00183010 / 0.00037575 / 0.99999993 / 220/220 | 0.00282860 / 0.00073266 / 0.99999973 / 618/620 |
| 9 | L6 DeltaNet | 0.00184464 / 0.00035542 / 0.99999994 / 280/280 | 0.00198102 / 0.00032484 / 0.99999995 / 220/220 | 0.00316152 / 0.00077659 / 0.99999970 / 619/620 |
| 10 | L7 attention | 0.00660795 / 0.00129656 / 0.99999916 / 279/280 | 0.00187254 / 0.00031826 / 0.99999995 / 220/220 | 0.00195456 / 0.00038493 / 0.99999993 / 620/620 |
| 11 | L8 DeltaNet | 0.00370741 / 0.00044129 / 0.99999990 / 279/280 | 0.00182414 / 0.00032737 / 0.99999995 / 220/220 | 0.00308943 / 0.00044442 / 0.99999990 / 620/620 |
| 12 | L9 DeltaNet | 0.00295973 / 0.00033656 / 0.99999994 / 280/280 | 0.00296021 / 0.00030581 / 0.99999995 / 220/220 | 0.00193810 / 0.00036037 / 0.99999994 / 620/620 |
| 13 | L10 DeltaNet | 0.00189137 / 0.00031336 / 0.99999995 / 280/280 | 0.00217152 / 0.00030289 / 0.99999995 / 220/220 | 0.00337053 / 0.00113308 / 0.99999936 / 618/620 |
| 14 | L11 attention | 0.00300455 / 0.00032098 / 0.99999995 / 280/280 | 0.00304222 / 0.00032204 / 0.99999995 / 220/220 | 0.00179935 / 0.00033954 / 0.99999994 / 620/620 |
| 15 | L12 DeltaNet | 0.00229979 / 0.00032029 / 0.99999995 / 280/280 | 0.00226641 / 0.00031401 / 0.99999995 / 220/220 | 0.00434100 / 0.00099876 / 0.99999950 / 619/620 |
| 16 | L13 DeltaNet | 0.00381184 / 0.00031972 / 0.99999995 / 280/280 | 0.00188851 / 0.00030539 / 0.99999995 / 220/220 | 0.00295067 / 0.00038895 / 0.99999992 / 620/620 |
| 17 | L14 DeltaNet | 0.00342417 / 0.00038795 / 0.99999992 / 280/280 | 0.00224590 / 0.00034287 / 0.99999994 / 220/220 | 0.00262165 / 0.00045468 / 0.99999990 / 620/620 |
| 18 | L15 attention | 0.00237703 / 0.00040801 / 0.99999992 / 280/280 | 0.00235748 / 0.00039471 / 0.99999992 / 220/220 | 0.00235319 / 0.00065269 / 0.99999979 / 619/620 |
| 19 | L16 DeltaNet | 0.00184488 / 0.00039335 / 0.99999992 / 280/280 | 0.00266576 / 0.00035549 / 0.99999994 / 220/220 | 0.00280285 / 0.00069235 / 0.99999976 / 619/620 |
| 20 | L17 DeltaNet | 0.00758711 / 0.00146676 / 0.99999892 / 279/280 | 0.00244999 / 0.00035256 / 0.99999994 / 220/220 | 0.00722986 / 0.00146639 / 0.99999892 / 619/620 |
| 21 | L18 DeltaNet | 0.00274515 / 0.00041584 / 0.99999991 / 280/280 | 0.00338745 / 0.00037417 / 0.99999993 / 220/220 | 0.00254917 / 0.00052143 / 0.99999986 / 620/620 |
| 22 | L19 attention | 0.00223589 / 0.00038142 / 0.99999993 / 280/280 | 0.00223875 / 0.00037143 / 0.99999993 / 220/220 | 0.00331736 / 0.00046125 / 0.99999989 / 620/620 |
| 23 | L20 DeltaNet | 0.00233221 / 0.00047748 / 0.99999989 / 280/280 | 0.00189209 / 0.00043650 / 0.99999990 / 220/220 | 0.00288439 / 0.00065652 / 0.99999978 / 620/620 |
| 24 | L21 DeltaNet | 0.00362635 / 0.00044880 / 0.99999990 / 280/280 | 0.00184822 / 0.00040271 / 0.99999992 / 220/220 | 0.00467016 / 0.00120524 / 0.99999927 / 619/620 |
| 25 | L22 DeltaNet | 0.00272465 / 0.00050643 / 0.99999987 / 280/280 | 0.00271130 / 0.00043288 / 0.99999991 / 220/220 | 0.00271225 / 0.00070302 / 0.99999975 / 620/620 |
| 26 | L23 attention | 0.00626945 / 0.00040125 / 0.99999992 / 280/280 | 0.00627041 / 0.00036991 / 0.99999993 / 220/220 | 0.00630188 / 0.00050065 / 0.99999987 / 620/620 |
| 27 | L24 DeltaNet | 0.00693324 / 0.00180351 / 0.99999837 / 279/280 | 0.00839617 / 0.00172037 / 0.99999852 / 219/220 | 0.00672626 / 0.00100162 / 0.99999950 / 619/620 |
| 28 | L25 DeltaNet | 0.00305414 / 0.00052956 / 0.99999986 / 280/280 | 0.00312567 / 0.00045517 / 0.99999990 / 220/220 | 0.00258780 / 0.00074504 / 0.99999972 / 620/620 |
| 29 | L26 DeltaNet | 0.00318193 / 0.00054340 / 0.99999985 / 280/280 | 0.00598717 / 0.00049390 / 0.99999988 / 220/220 | 0.00603390 / 0.00086807 / 0.99999962 / 620/620 |
| 30 | L27 attention | 0.00485897 / 0.00048696 / 0.99999988 / 280/280 | 0.01406304 / 0.00256900 / 0.99999670 / 219/220 | 0.01046125 / 0.00200421 / 0.99999799 / 619/620 |
| 31 | L28 DeltaNet | 0.00331974 / 0.00052018 / 0.99999986 / 280/280 | 0.00328445 / 0.00046994 / 0.99999989 / 220/220 | 0.01085922 / 0.00284344 / 0.99999596 / 619/620 |
| 32 | L29 DeltaNet | 0.00334167 / 0.00052011 / 0.99999986 / 280/280 | 0.00311518 / 0.00046542 / 0.99999989 / 220/220 | 0.01335961 / 0.00270808 / 0.99999633 / 619/620 |
| 33 | L30 DeltaNet | 0.00474656 / 0.00082847 / 0.99999966 / 280/280 | 0.00293446 / 0.00060560 / 0.99999982 / 220/220 | 0.00656271 / 0.00110874 / 0.99999939 / 620/620 |
| 34 | L31 attention | 0.00464344 / 0.00093498 / 0.99999956 / 280/280 | 0.00461674 / 0.00090946 / 0.99999959 / 220/220 | 0.02046015 / 0.00445359 / 0.99999008 / 616/620 |
| 35 | L32 DeltaNet | 0.00537062 / 0.00061647 / 0.99999981 / 280/280 | 0.00303698 / 0.00051892 / 0.99999987 / 220/220 | 0.00624180 / 0.00089255 / 0.99999960 / 620/620 |
| 36 | L33 DeltaNet | 0.00468826 / 0.00064894 / 0.99999979 / 280/280 | 0.00472832 / 0.00059983 / 0.99999982 / 220/220 | 0.01949307 / 0.00310540 / 0.99999518 / 619/620 |
| 37 | L34 DeltaNet | 0.00461864 / 0.00077475 / 0.99999970 / 280/280 | 0.00463867 / 0.00069394 / 0.99999976 / 220/220 | 0.00319147 / 0.00113946 / 0.99999935 / 620/620 |
| 38 | L35 attention | 0.00572681 / 0.00075561 / 0.99999971 / 280/280 | 0.00573444 / 0.00070798 / 0.99999975 / 220/220 | 0.01415689 / 0.00245342 / 0.99999699 / 619/620 |
| 39 | L36 DeltaNet | 0.01614189 / 0.00164953 / 0.99999865 / 280/280 | 0.02716221 / 0.00371771 / 0.99999311 / 219/220 | 0.03180218 / 0.00246122 / 0.99999697 / 620/620 |
| 40 | L37 DeltaNet | 0.01351213 / 0.00108320 / 0.99999941 / 280/280 | 0.01424599 / 0.00100910 / 0.99999949 / 220/220 | 0.04023126 / 0.00345337 / 0.99999404 / 619/620 |
| 41 | L38 DeltaNet | 0.00353241 / 0.00070297 / 0.99999975 / 280/280 | 0.00316525 / 0.00060415 / 0.99999982 / 220/220 | 0.00546455 / 0.00090399 / 0.99999959 / 620/620 |
| 42 | L39 attention | 0.00584412 / 0.00124475 / 0.99999923 / 280/280 | 0.02452722 / 0.00284905 / 0.99999594 / 219/220 | 0.00633842 / 0.00159300 / 0.99999873 / 620/620 |
| 43 | L40 DeltaNet | 0.00479263 / 0.00116632 / 0.99999932 / 280/280 | 0.00720310 / 0.00108139 / 0.99999942 / 220/220 | 0.02374430 / 0.00337071 / 0.99999432 / 619/620 |
| 44 | L41 DeltaNet | 0.00515509 / 0.00125685 / 0.99999921 / 280/280 | 0.00869477 / 0.00117873 / 0.99999931 / 220/220 | 0.00686532 / 0.00169043 / 0.99999857 / 620/620 |
| 45 | L42 DeltaNet | 0.00459009 / 0.00105954 / 0.99999944 / 280/280 | 0.00469160 / 0.00105974 / 0.99999944 / 220/220 | 0.02853617 / 0.00261247 / 0.99999659 / 619/620 |
| 46 | L43 attention | 0.00338378 / 0.00085245 / 0.99999964 / 280/280 | 0.00386667 / 0.00075683 / 0.99999971 / 220/220 | 0.02739996 / 0.00249018 / 0.99999690 / 619/620 |
| 47 | L44 DeltaNet | 0.04257610 / 0.00452582 / 0.99998976 / 279/280 | 0.04462528 / 0.00283583 / 0.99999598 / 220/220 | 0.03088617 / 0.00428186 / 0.99999083 / 620/620 |
| 48 | L45 DeltaNet | 0.01404166 / 0.00231823 / 0.99999735 / 280/280 | 0.01789546 / 0.00225050 / 0.99999750 / 220/220 | 0.01990128 / 0.00327646 / 0.99999463 / 619/620 |
| 49 | L46 DeltaNet | 0.05731058 / 0.00284169 / 0.99999605 / 280/280 | 0.06106579 / 0.00264370 / 0.99999656 / 220/220 | 0.07840908 / 0.00352308 / 0.99999379 / 619/620 |
| 50 | L47 attention | 0.03929138 / 0.00128678 / 0.99999918 / 280/280 | 0.02687073 / 0.00087815 / 0.99999961 / 220/220 | 0.02975082 / 0.00121144 / 0.99999927 / 620/620 |
| 51 | Final mixer | 0.12500000 / 0.00028752 / 0.99999996 | 0.06250000 / 0.00024615 / 0.99999997 | 0.12500000 / 0.00029659 / 0.99999996 |
| 52 | LM head | 0.05135179 / 0.00222573 / 0.99999752 | 0.06136894 / 0.00220727 / 0.99999756 | 0.03818130 / 0.00171715 / 0.99999853 |

## Chained prefill

Fresh state per prompt, normal 64-row chunks, all 48 blocks, causal DeltaNet and KV state across chunks. Each row uses the production last-row head projection and greedy sampler. Reference tail comparisons span the last min(32, T) positions. Route overlap is the unordered intersection of the ten selected experts at each layer and position.

| Prompt | Argmax | Routes | Tail max abs | Tail rel-L2 | Tail cosine |
| --- | --- | --- | --- | --- | --- |
| smoke2/p0 | 28/28 (100.000%) | 13343/13440 (99.278%) | 1.14615440 | 0.02464713 | 0.99969639 |
| smoke2/p1 | 22/22 (100.000%) | 10502/10560 (99.451%) | 1.14008570 | 0.02256764 | 0.99974532 |
| smoke2/p2 | 60/62 (96.774%) | 29423/29760 (98.868%) | 1.51554406 | 0.04521777 | 0.99898486 |
| assist/p0 | 61/61 (100.000%) | 29000/29280 (99.044%) | 0.94150734 | 0.03563893 | 0.99937762 |
| assist/p1 | 115/115 (100.000%) | 54489/55200 (98.712%) | 1.20171738 | 0.04036486 | 0.99918596 |
| assist/p2 | 91/91 (100.000%) | 43402/43680 (99.364%) | 1.02027941 | 0.02324453 | 0.99973005 |

Chained top-ten set intersections by layer. Every individual route was also checked to contain ten distinct, valid expert IDs.

| Layer | smoke2/p0 | smoke2/p1 | smoke2/p2 | assist/p0 | assist/p1 | assist/p2 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 280/280 | 220/220 | 619/620 | 609/610 | 1146/1150 | 907/910 |
| 1 | 280/280 | 220/220 | 619/620 | 609/610 | 1143/1150 | 909/910 |
| 2 | 280/280 | 220/220 | 619/620 | 609/610 | 1145/1150 | 910/910 |
| 3 | 280/280 | 218/220 | 616/620 | 608/610 | 1144/1150 | 908/910 |
| 4 | 280/280 | 219/220 | 620/620 | 607/610 | 1137/1150 | 906/910 |
| 5 | 279/280 | 220/220 | 617/620 | 608/610 | 1140/1150 | 909/910 |
| 6 | 280/280 | 218/220 | 618/620 | 608/610 | 1142/1150 | 908/910 |
| 7 | 279/280 | 220/220 | 617/620 | 608/610 | 1143/1150 | 906/910 |
| 8 | 279/280 | 219/220 | 618/620 | 607/610 | 1143/1150 | 909/910 |
| 9 | 280/280 | 220/220 | 619/620 | 607/610 | 1146/1150 | 908/910 |
| 10 | 279/280 | 220/220 | 619/620 | 607/610 | 1144/1150 | 909/910 |
| 11 | 280/280 | 220/220 | 617/620 | 607/610 | 1145/1150 | 907/910 |
| 12 | 278/280 | 220/220 | 618/620 | 606/610 | 1140/1150 | 906/910 |
| 13 | 280/280 | 220/220 | 614/620 | 610/610 | 1142/1150 | 905/910 |
| 14 | 280/280 | 220/220 | 620/620 | 607/610 | 1142/1150 | 904/910 |
| 15 | 279/280 | 219/220 | 615/620 | 606/610 | 1142/1150 | 905/910 |
| 16 | 279/280 | 219/220 | 618/620 | 607/610 | 1146/1150 | 906/910 |
| 17 | 280/280 | 220/220 | 614/620 | 609/610 | 1138/1150 | 905/910 |
| 18 | 278/280 | 220/220 | 618/620 | 609/610 | 1143/1150 | 909/910 |
| 19 | 279/280 | 220/220 | 616/620 | 607/610 | 1139/1150 | 898/910 |
| 20 | 280/280 | 220/220 | 616/620 | 609/610 | 1140/1150 | 906/910 |
| 21 | 278/280 | 219/220 | 613/620 | 607/610 | 1140/1150 | 904/910 |
| 22 | 279/280 | 219/220 | 618/620 | 608/610 | 1138/1150 | 907/910 |
| 23 | 279/280 | 220/220 | 616/620 | 609/610 | 1132/1150 | 901/910 |
| 24 | 275/280 | 220/220 | 615/620 | 604/610 | 1143/1150 | 907/910 |
| 25 | 280/280 | 220/220 | 613/620 | 607/610 | 1139/1150 | 908/910 |
| 26 | 279/280 | 220/220 | 612/620 | 607/610 | 1136/1150 | 907/910 |
| 27 | 278/280 | 217/220 | 611/620 | 601/610 | 1141/1150 | 902/910 |
| 28 | 276/280 | 219/220 | 614/620 | 607/610 | 1133/1150 | 908/910 |
| 29 | 277/280 | 220/220 | 611/620 | 599/610 | 1140/1150 | 905/910 |
| 30 | 276/280 | 219/220 | 606/620 | 601/610 | 1127/1150 | 905/910 |
| 31 | 279/280 | 219/220 | 604/620 | 600/610 | 1128/1150 | 905/910 |
| 32 | 276/280 | 220/220 | 606/620 | 601/610 | 1135/1150 | 902/910 |
| 33 | 279/280 | 218/220 | 610/620 | 602/610 | 1136/1150 | 904/910 |
| 34 | 279/280 | 219/220 | 616/620 | 604/610 | 1132/1150 | 907/910 |
| 35 | 278/280 | 218/220 | 611/620 | 596/610 | 1124/1150 | 899/910 |
| 36 | 275/280 | 217/220 | 610/620 | 600/610 | 1127/1150 | 902/910 |
| 37 | 274/280 | 218/220 | 609/620 | 600/610 | 1122/1150 | 900/910 |
| 38 | 277/280 | 218/220 | 613/620 | 606/610 | 1128/1150 | 904/910 |
| 39 | 277/280 | 216/220 | 607/620 | 599/610 | 1129/1150 | 900/910 |
| 40 | 276/280 | 215/220 | 604/620 | 604/610 | 1123/1150 | 900/910 |
| 41 | 275/280 | 217/220 | 604/620 | 596/610 | 1116/1150 | 902/910 |
| 42 | 274/280 | 216/220 | 609/620 | 599/610 | 1128/1150 | 898/910 |
| 43 | 275/280 | 219/220 | 605/620 | 600/610 | 1120/1150 | 899/910 |
| 44 | 275/280 | 219/220 | 598/620 | 594/610 | 1119/1150 | 896/910 |
| 45 | 277/280 | 213/220 | 609/620 | 592/610 | 1120/1150 | 898/910 |
| 46 | 276/280 | 216/220 | 604/620 | 596/610 | 1125/1150 | 896/910 |
| 47 | 275/280 | 219/220 | 608/620 | 597/610 | 1118/1150 | 896/910 |

| Prompt | Zero-based position | Reference winner (score) | Engine choice, reference #2 (score) | Reference top-two gap |
| --- | --- | --- | --- | --- |
| smoke2/p2 | 20 | 14107 (19.5) | 248046 (19.3594) | 0.140625 |
| smoke2/p2 | 34 | 2048 (13.3438) | 248046 (13.2969) | 0.046875 |

The supplemental exllamav3 run reproduced tokens, argmax IDs, expert IDs and frozen tail logits exactly for all six prompts before its top-two dump was used.

## Single-token decode

For each prompt, the engine prefills the prefix ending eight tokens early, then advances one ground-truth token at a time. Each row compares all vocabulary scores against both the same-position, normal-chunk prefill and the frozen teacher-forced reference. Positions are zero-based.

Decode agreed with prefill on 48/48 greedy choices and with exllamav3 on 48/48. Decode/prefill rel-L2 range 0.00174843 to 0.11071379.

The largest decode/prefill difference occurred at smoke2/p1 position 21. Its maximum absolute error was 1.03375316 and cosine was 0.99388811. All three paths chose token 248068.

| Prompt | Position | Decode | Prefill | Reference | vs prefill max / rel / cosine | vs reference max / rel / cosine |
| --- | --- | --- | --- | --- | --- | --- |
| smoke2/p0 | 20 | 248046 | 248046 | 248046 | 0.69853759 / 0.05298661 / 0.99860380 | 0.79110193 / 0.05341819 / 0.99858173 |
| smoke2/p0 | 21 | 248046 | 248046 | 248046 | 0.26584029 / 0.01849443 / 0.99982902 | 0.27260542 / 0.01919331 / 0.99981638 |
| smoke2/p0 | 22 | 248046 | 248046 | 248046 | 0.98330688 / 0.06075912 / 0.99816771 | 1.08618355 / 0.06127642 / 0.99812241 |
| smoke2/p0 | 23 | 198 | 198 | 198 | 0.38197136 / 0.02077642 / 0.99979675 | 0.11196566 / 0.00577605 / 0.99998356 |
| smoke2/p0 | 24 | 248045 | 248045 | 248045 | 0.21729803 / 0.02154882 / 0.99976845 | 0.27172232 / 0.02804560 / 0.99960664 |
| smoke2/p0 | 25 | 74455 | 74455 | 74455 | 0.91374207 / 0.10075045 / 0.99521160 | 0.24019933 / 0.02886755 / 0.99958352 |
| smoke2/p0 | 26 | 198 | 198 | 198 | 0.05528641 / 0.00273298 / 0.99999646 | 0.10538292 / 0.00633851 / 0.99998051 |
| smoke2/p0 | 27 | 248068 | 248068 | 248068 | 0.60049236 / 0.05833754 / 0.99829736 | 0.75422525 / 0.08768673 / 0.99616234 |
| smoke2/p1 | 14 | 248046 | 248046 | 248046 | 0.37325573 / 0.03043974 / 0.99953814 | 0.37264371 / 0.03011157 / 0.99955516 |
| smoke2/p1 | 15 | 248046 | 248046 | 248046 | 1.04328728 / 0.06014776 / 0.99818950 | 0.94254494 / 0.04798621 / 0.99884889 |
| smoke2/p1 | 16 | 248046 | 248046 | 248046 | 0.99500561 / 0.03899341 / 0.99927108 | 1.01412768 / 0.04581209 / 0.99902906 |
| smoke2/p1 | 17 | 198 | 198 | 198 | 0.08153534 / 0.00444253 / 0.99999104 | 0.08798945 / 0.00488743 / 0.99998807 |
| smoke2/p1 | 18 | 248045 | 248045 | 248045 | 0.47282410 / 0.04024305 / 0.99920687 | 0.58471751 / 0.05514764 / 0.99853860 |
| smoke2/p1 | 19 | 74455 | 74455 | 74455 | 1.09916115 / 0.10443130 / 0.99464099 | 0.84869385 / 0.07978514 / 0.99685876 |
| smoke2/p1 | 20 | 198 | 198 | 198 | 0.09346581 / 0.00300737 / 0.99999563 | 0.16840386 / 0.01027561 / 0.99994730 |
| smoke2/p1 | 21 | 248068 | 248068 | 248068 | 1.03375316 / 0.11071379 / 0.99388811 | 0.45469427 / 0.04715062 / 0.99890908 |
| smoke2/p2 | 54 | 248046 | 248046 | 248046 | 0.17472517 / 0.01104563 / 0.99993970 | 0.39919949 / 0.02229450 / 0.99976850 |
| smoke2/p2 | 55 | 248046 | 248046 | 248046 | 0.26645124 / 0.01091045 / 0.99994141 | 0.39388859 / 0.02517734 / 0.99968451 |
| smoke2/p2 | 56 | 248046 | 248046 | 248046 | 0.65545200 / 0.04468714 / 0.99902582 | 0.54547703 / 0.04520867 / 0.99898383 |
| smoke2/p2 | 57 | 198 | 198 | 198 | 0.10994959 / 0.00458229 / 0.99998971 | 0.12248038 / 0.00653318 / 0.99997943 |
| smoke2/p2 | 58 | 248045 | 248045 | 248045 | 0.48308039 / 0.05002387 / 0.99875525 | 1.16418481 / 0.13655668 / 0.99097450 |
| smoke2/p2 | 59 | 74455 | 74455 | 74455 | 0.48665190 / 0.06488766 / 0.99789278 | 0.61875665 / 0.07506920 / 0.99718878 |
| smoke2/p2 | 60 | 198 | 198 | 198 | 0.77707100 / 0.02865697 / 0.99958999 | 0.33454898 / 0.02210309 / 0.99975573 |
| smoke2/p2 | 61 | 248068 | 248068 | 248068 | 0.64754105 / 0.06511978 / 0.99789902 | 0.79152557 / 0.11167087 / 0.99379455 |
| assist/p0 | 53 | 494 | 494 | 494 | 0.04316497 / 0.00284914 / 0.99999600 | 0.62111187 / 0.02103303 / 0.99983696 |
| assist/p0 | 54 | 279 | 279 | 279 | 0.03571463 / 0.00259376 / 0.99999665 | 0.31994057 / 0.01953489 / 0.99987392 |
| assist/p0 | 55 | 472 | 472 | 472 | 0.10107636 / 0.00742359 / 0.99997249 | 0.79891682 / 0.02731332 / 0.99975230 |
| assist/p0 | 56 | 2770 | 2770 | 2770 | 0.13456482 / 0.01045351 / 0.99994540 | 0.63326931 / 0.02390422 / 0.99973987 |
| assist/p0 | 57 | 11 | 11 | 11 | 0.13702607 / 0.01045211 / 0.99994543 | 0.46657658 / 0.02847685 / 0.99964843 |
| assist/p0 | 58 | 32966 | 32966 | 32966 | 0.21964562 / 0.01951323 / 0.99981082 | 0.60911179 / 0.03579838 / 0.99947372 |
| assist/p0 | 59 | 13 | 13 | 13 | 0.18297386 / 0.01788025 / 0.99984896 | 0.58080959 / 0.04110130 / 0.99920188 |
| assist/p0 | 60 | 248046 | 248046 | 248046 | 0.10191131 / 0.00531301 / 0.99998605 | 0.39176440 / 0.02007420 / 0.99980923 |
| assist/p1 | 107 | 279 | 279 | 279 | 0.02031535 / 0.00248656 / 0.99999804 | 0.20738792 / 0.01732463 / 0.99985785 |
| assist/p1 | 108 | 9057 | 9057 | 9057 | 0.02203369 / 0.00174843 / 0.99999847 | 0.13806343 / 0.01418770 / 0.99991978 |
| assist/p1 | 109 | 3578 | 3578 | 3578 | 0.16024160 / 0.00948702 / 0.99995508 | 0.24780297 / 0.01584548 / 0.99987669 |
| assist/p1 | 110 | 314 | 314 | 314 | 0.33934784 / 0.02928964 / 0.99957108 | 0.32168007 / 0.02782155 / 0.99962103 |
| assist/p1 | 111 | 1510 | 1510 | 1510 | 0.04627228 / 0.00524560 / 0.99998662 | 0.22713017 / 0.02640652 / 0.99967786 |
| assist/p1 | 112 | 77 | 77 | 77 | 0.30125141 / 0.02497744 / 0.99969556 | 0.71253014 / 0.09355760 / 0.99601738 |
| assist/p1 | 113 | 7561 | 7561 | 7561 | 0.11241198 / 0.01798261 / 0.99984086 | 0.28792620 / 0.02517379 / 0.99969693 |
| assist/p1 | 114 | 248046 | 248046 | 248046 | 0.13089651 / 0.00566541 / 0.99998473 | 0.40998125 / 0.02842171 / 0.99962571 |
| assist/p2 | 83 | 321 | 321 | 321 | 0.02985668 / 0.00232769 / 0.99999737 | 0.20293999 / 0.01378588 / 0.99990541 |
| assist/p2 | 84 | 3817 | 3817 | 3817 | 0.03155255 / 0.00262952 / 0.99999656 | 0.18183994 / 0.00875688 / 0.99996292 |
| assist/p2 | 85 | 16757 | 16757 | 16757 | 0.02623653 / 0.00244282 / 0.99999704 | 0.19065094 / 0.01444289 / 0.99989640 |
| assist/p2 | 86 | 1345 | 1345 | 1345 | 0.03360820 / 0.00275255 / 0.99999656 | 0.97359800 / 0.03290434 / 0.99946047 |
| assist/p2 | 87 | 6866 | 6866 | 6866 | 0.04087448 / 0.00260203 / 0.99999662 | 0.27712345 / 0.02003519 / 0.99979998 |
| assist/p2 | 88 | 8390 | 8390 | 8390 | 0.03984880 / 0.00289619 / 0.99999603 | 0.29363811 / 0.02649759 / 0.99965342 |
| assist/p2 | 89 | 13 | 13 | 13 | 0.06119394 / 0.00306727 / 0.99999536 | 0.38146544 / 0.03225333 / 0.99948295 |
| assist/p2 | 90 | 248046 | 248046 | 248046 | 0.46684074 / 0.02689380 / 0.99963842 | 0.51615971 / 0.03365360 / 0.99943443 |

## Public CLI and checkpoint chat template

Each prompt was run once by catalog ID and once by absolute checkpoint path, with greedy sampling and a 32-token limit. Both invocations produced identical token IDs and bytes on every prompt. The checkpoint Hugging Face tokenizer independently decoded each sequence to the text printed by the CLI. The samples stop during the opening reasoning text when the generation budget is exhausted.

| Prompt | ID / path token IDs | Checkpoint decode, with the initial thinking marker elided |
| --- | --- | --- |
| smoke2/p0 | 32/32 | The user wants a Rust function that computes the n-th Fibonacci number iteratively, plus a two-sentence explanation. Let me write a clean, idi |
| smoke2/p1 | 32/32 | The user is asking a straightforward factual question about Canada's capital and its province. The capital of Canada is Ottawa, and it is located in the province |
| smoke2/p2 | 32/32 | The user is asking me to list the first three commands I would run to investigate a Rust compilation error: \`error[E0425]: cannot |

For the token test, the first user asks where Ottawa is. The assistant has reasoning content “It is in Canada.” and answers “In Ontario.” The second user asks “And Toronto?” The checkpoint Jinja was rendered with a generation prompt using Hugging Face Transformers 4.57.6. Both the CLI string formatter and the server segment tokenizer matched HF on all 82 tokens with thinking enabled and all 42 with thinking disabled.

## Precision fixes and boundaries

1. At base 02e7209, smoke2/p2 module 34 (attention layer 31) matched 613/620 routed IDs with isolated rel-L2 0.00650736. The Flash-Next mixer returns fp16-rounded values in an fp32 buffer. The EXL3 wrapper converted them to bf16 on entry to the projections. Commit 88deb30 passes the mixer buffer through in its native storage and reads it in the input rotation (current `crates/m3tis-models/src/qwen4_exp.rs:489`, `kernels/exl3_dense.cu:517`). The isolated result after that change was 614/620 and 0.00545366. With both fixes the same measurement is 616/620 and 0.00445359.

2. On top of that correction, chained prefill still had 179864/181920 (98.870%) routing agreement and 375/379 (98.945%) greedy agreement. The dense-attention path inherited bf16 Q/K/V, cache and gated outputs from Qwen3.5. Exllamav3 uses fp16 for these values. Commit 96e1780 gives the Flash-Next path fp16 dense projection outputs, RoPE/KV storage and gated attention (`crates/m3tis-models/src/qwen4_exp.rs:589`, `crates/m3tis-cuda/src/qwen35_ops.rs:47`, `kernels/qwen35_ops.cu:360`). Chained results became 180159/181920 (99.032%) and 377/379 (99.472%).

| Isolated block subset | Worst rel-L2 | Expert-set agreement |
| --- | --- | --- |
| Q3 early | 0.00373739 | 4475/4480 (99.888%) |
| Q2.5 middle | 0.00445359 | 44767/44800 (99.926%) |
| Q3 late | 0.00452582 | 4477/4480 (99.933%) |
| Full attention | 0.00445359 | 13427/13440 (99.903%) |
| DeltaNet | 0.00452582 | 40292/40320 (99.931%) |

At layer 44 the frozen-input test shows a local rise. Replaying exllamav3 itself from the stored fp16 stream produces the same rise. On p0 the reference replay error against its original output increases from 0.000825 at layer 43 to 0.003473 at 44. On p2 it increases from 0.000922 to 0.003428. The generator saves a half-precision copy of the four-stream residual while the live model carries it in fp32. The replay measures the combined effect of refeeding the stored input and running that module separately.

The submodule checks below use identical exllamav3 replay inputs for each mixer and MoE. Mixer and MoE effect columns multiply their output error by the native HC post-gate and divide its norm by the reference end-of-block norm. Exact-branch rel-L2 measures the residual error after substituting the reference mixer and MoE outputs at both residual adds. The mixer is dense attention at layers 3, 43 and 47 in this table and Gated DeltaNet elsewhere.

| Layer | Prompt | Reference replay vs frozen rel-L2 | Mixer vs replay rel-L2 | MoE vs replay rel-L2 | Exact-branch rel-L2 | Mixer effect | MoE effect |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | p0 | 0.00039482894 | 0.003036 | 0.001655 | 0.000006 | 0.000255 | 0.000113 |
| 3 | p2 | 0.00040596857 | 0.003041 | 0.001672 | 0.000007 | 0.000261 | 0.000139 |
| 4 | p0 | 0.00082646206 | 0.005240 | 0.001045 | 0.000035 | 0.000202 | 0.000880 |
| 4 | p2 | 0.0006607694 | 0.005943 | 0.001087 | 0.000016 | 0.000267 | 0.000897 |
| 40 | p0 | 0.00082097016 | 0.005665 | 0.002259 | 0.000010 | 0.001054 | 0.000278 |
| 40 | p2 | 0.0012210911 | 0.007436 | 0.002147 | 0.000011 | 0.001527 | 0.000365 |
| 43 | p0 | 0.00082480744 | 0.007624 | 0.002023 | 0.000009 | 0.000715 | 0.000292 |
| 43 | p2 | 0.00092166296 | 0.008103 | 0.002194 | 0.000011 | 0.000851 | 0.000326 |
| 44 | p0 | 0.0034727643 | 0.009208 | 0.002283 | 0.000013 | 0.002974 | 0.000280 |
| 44 | p2 | 0.0034278685 | 0.011425 | 0.002341 | 0.000018 | 0.004220 | 0.000304 |
| 45 | p0 | 0.0015425445 | 0.004339 | 0.001614 | 0.000018 | 0.002258 | 0.000367 |
| 45 | p2 | 0.0024043827 | 0.005721 | 0.001959 | 0.000024 | 0.003122 | 0.000365 |
| 46 | p0 | 0.0018138847 | 0.005639 | 0.001632 | 0.000022 | 0.002739 | 0.000297 |
| 46 | p2 | 0.002221928 | 0.006581 | 0.002147 | 0.000025 | 0.003278 | 0.000292 |
| 47 | p0 | 0.0011023452 | 0.003348 | 0.001536 | 0.000011 | 0.000286 | 0.001075 |
| 47 | p2 | 0.0012193822 | 0.003323 | 0.001670 | 0.000016 | 0.000307 | 0.001024 |

On smoke2/p2 at layer 44, the mixer error contributes 0.004220 in end-of-block units, compared with 0.000304 for MoE. The same-input MoE error is 0.002194 at layer 43 and 0.002341 at layer 44. The local increase occurs mainly in Gated DeltaNet. On identical branch inputs its raw output reaches 0.011425 rel-L2, while the entire block remains within 0.004282 of the frozen reference. The relative contributions of the recurrent accumulation and surrounding casts remain unresolved. Trial changes to GDN casting and expert SwiGLU precision did not meet the chained routing threshold and were discarded.

Per-prompt rates vary. Smoke2/p2 greedy agreement and the routing rates on smoke2/p2 and assist/p1 fall below the corresponding aggregate cutoffs. Coverage spans teacher-forced lengths 22–115, normal chunk transitions on the two longest prompts, and 32 generated tokens on three prompts. The 2,051-token ceiling, longer-context QSA, MTP and other GPU architectures were outside the measured coverage.

## Review findings (Sonnet 5.5, 2026-12-03)

An independent review reproduced the numbers above and added these facts.

**Accuracy is at the reference's own noise floor, not at a fixed percentage.** The 98% greedy and 99% routing
bars only describe prompts of 22-115 tokens. On the first 2,051 tokens of `agent/p0`, with dense attention on
both sides:

| Comparison | Greedy | Routes |
|---|---|---|
| Engine vs exllamav3 on the 2,051-token prefix | 1820/2051 (88.7%) | 94.7% |
| exllamav3 6,144-token run vs its own 2,051-token run, same positions | 1815/2051 (88.5%) | 95.0% |

Both pairs agree on 622 of 624 positions where the reference top-two gap is above 4. Unit 4 must therefore score
against this floor: compare engine-vs-reference agreement with reference-vs-reference agreement, and require
agreement on positions with a clear top-two gap. The 98.87% to 99.03% routing change above, and the GDN and
SwiGLU trials rejected on the 99% bar, are weak evidence either way.

**Decode vs prefill rel-L2 up to 0.11 is floating-point order, not a state bug.** Two >8-row chunks equal one
chunk bit for bit, and eight 1-token steps equal one 8-row chunk bit for bit (`unit3_state_carry_exact`). The
remaining difference is the EXL3 kernel path for <=8 rows versus >8 rows: 3e-6 to 1e-5 per linear, first
visible in layer 0 GDN (1.9e-3). At layer 3 a 10th/11th expert router margin of 3e-5 to 5.6e-4 flips one
expert and the stream difference jumps to 3.5e-2. Against the reference, decode is no worse than prefill
(smoke2/p1 mean rel-L2 0.018 full prefill, 0.019 with an 8-row tail, 0.026 all 1-token; 22/22 argmax each).
Planted state bugs (KV position off by one, PLE conv state zeroed, n-gram history lost) all pass the cosine
bars of `unit3_decode_tail` with 0 argmax misses, which is why the bit-exact test exists.

**Layer 44 is ill-conditioned, not wrong.** Its GDN out projection cancels about 100x (31-49x in other
layers). Against fp64, the engine is off by 5-6e-4 there and exllamav3 by 3-4e-3.

**Precision gaps that remain** (older than this unit): GDN qkv, z and gated output are bf16 where exllamav3
uses fp16, fp32 and fp16; the shared expert is bf16 where exllamav3 uses fp16. Emulating fp32 z with fp16
output halves the gated-norm stage error at layer 44 (0.0069 to 0.0031) but moves the mixer only 0.0114 to
0.0104.

**Shared kernels:** all 29 existing `qwen35_ops` functions compile to identical machine code; the changed
`exl3_dense` epilogue gives 0 differing elements over 59,811,840 outputs. `glm53` and `inkling2` do not use
the changed paths.

**Context ceiling:** `max_ctx_ceiling: Some(2048)` on the catalog entry keeps Pi's `contextWindow` at 2048 and
`maxTokens` at 512 until QSA lands; the server refuses prompts of 2,048 tokens or more.

The top-two files the chained test needs for misses outside the frozen logits tail are committed under
`crates/m3tis-models/testdata/qwen4_exp/`; `M3TIS_QWEN4_EXTRA` is only needed for the full-head dump.

## Reproduction and validation

Use the engine worktree. The checkpoint is `~/models/Qwen3.8-Flash-Next-exl3-2.68bpw`. The frozen fixture root is `~/.cache/m3tis/reference/qwen4_exp`. The supplied head fixture consists of the final 32 rows and all greedy IDs. The local supplement also includes the full head for smoke2/p2 and all-position top-two scores. The reference generator can now reproduce those additions into an independent directory with `--full-head --top2`. The original suite manifests contain the exact prompt texts.

```bash
mkdir -p target
cp -r /home/riels/Projects/Personal/M3TiS/target/exl3-reference target/
export M3TIS_QWEN4_EXTRA="$PWD/target/qwen4-unit3/extra"
model="$HOME/models/Qwen3.8-Flash-Next-exl3-2.68bpw"
ref="$HOME/.cache/m3tis/reference/qwen4_exp"
# On a fresh checkout, prepare the same reference supplements, one suite at a time.
mkdir -p "$M3TIS_QWEN4_EXTRA"
jq -c '.prompts[] | {text}' "$ref/smoke2/manifest.json" >target/qwen4-unit3/smoke2.jsonl
jq -c '.prompts[] | {text}' "$ref/assist/manifest.json" >target/qwen4-unit3/assist.jsonl
~/.venvs/exl3/bin/python tools/qwen4_exp_reference.py "$model" "$M3TIS_QWEN4_EXTRA/smoke2" --prompts target/qwen4-unit3/smoke2.jsonl --no-hidden --full-head --top2
~/.venvs/exl3/bin/python tools/qwen4_exp_reference.py "$model" "$M3TIS_QWEN4_EXTRA/assist" --prompts target/qwen4-unit3/assist.jsonl --no-hidden --top2
```

All commands below passed. The ignored CUDA EXL3 filter skips two throughput benchmarks. The format/cache run includes the AVX2 mathematical parity test. Its previously attached timing loop is now an independently invocable ignored benchmark. The extra standard CUDA EXL3 check excludes the unrelated requantization speed check. GPU checks used a separate monitored process for each invocation. The public commands are shown with their literal prompt token IDs.

```bash
cargo check --workspace
cargo build -p m3tis-cli
cargo test -p m3tis-format -p m3tis-cache -- --test-threads=1
cargo test -p m3tis-cuda exl3 -- --ignored --skip bench --test-threads=1
cargo test -p m3tis-cuda exl3 -- --skip quality_and_speed --test-threads=1
cargo test -p m3tis-cuda qwen4_exp_ops -- --test-threads=1
cargo test -p m3tis-cuda gpu_qwen35_full_attn_rope_gqa_splitkv_and_router_parity -- --test-threads=1
cargo test -p m3tis-format qwen_expert_tiles_match_exllamav3_fp16 -- --ignored --test-threads=1
cargo test -p m3tis-models smoke2_trunk -- --ignored --nocapture --test-threads=1
cargo test -p m3tis-models smoke2 -- --ignored --nocapture --test-threads=1
cargo test -p m3tis-models unit3_chained_prefill -- --ignored --nocapture --test-threads=1
cargo test -p m3tis-models unit3_decode_tail -- --ignored --nocapture --test-threads=1
cargo test -p m3tis-cli unit3_two_turn_chat_tokens -- --ignored --nocapture
```

| Suite | Cargo results (passed / failed / ignored) |
| --- | --- |
| format-cache | 6/0/1, 24/0/1, 0/0/0, 0/0/0 |
| exl3-ignored | 1/0/0 |
| exl3-standard | 4/0/3 |
| q4-ops | 3/0/0 |
| q35-attention | 1/0/0 |
| tile-reference | 1/0/0 |
| trunk-final | 1/0/0 |
| smoke2-final | 3/0/0 |
| unit3-final | 1/0/0 |
| decode-recheck | 1/0/0 |
| chat-engine | 1/0/0 |

```bash
target/debug/m3tis forward-check qwen3.8-flash-next --tokens 248045,846,198,7734,264,32671,709,421,4523,279,307,7324,76938,1324,1608,18971,13,79091,424,303,1330,22157,13,248046,198,248045,74455,198 --max-tokens 32 --max-ctx 128 --ram-gib 6 --vram-gib 2 --preset exact --temp 0 --decode-text
target/debug/m3tis forward-check /home/riels/models/Qwen3.8-Flash-Next-exl3-2.68bpw --tokens 248045,846,198,7734,264,32671,709,421,4523,279,307,7324,76938,1324,1608,18971,13,79091,424,303,1330,22157,13,248046,198,248045,74455,198 --max-tokens 32 --max-ctx 128 --ram-gib 6 --vram-gib 2 --preset exact --temp 0 --decode-text
target/debug/m3tis forward-check qwen3.8-flash-next --tokens 248045,846,198,3710,369,279,6511,314,6650,11,321,864,16355,369,424,303,30,248046,198,248045,74455,198 --max-tokens 32 --max-ctx 128 --ram-gib 6 --vram-gib 2 --preset exact --temp 0 --decode-text
target/debug/m3tis forward-check /home/riels/models/Qwen3.8-Flash-Next-exl3-2.68bpw --tokens 248045,846,198,3710,369,279,6511,314,6650,11,321,864,16355,369,424,303,30,248046,198,248045,74455,198 --max-tokens 32 --max-ctx 128 --ram-gib 6 --vram-gib 2 --preset exact --temp 0 --decode-text
target/debug/m3tis forward-check qwen3.8-flash-next --tokens 248045,846,198,2523,513,264,10505,8057,13,561,1228,1510,64460,1228,471,79,295,18,187652,52953,63,14107,440,1510,815,57972,15,19,17,20,5491,4021,1423,869,1510,4229,63,303,411,6676,27653,1697,279,1118,2250,10966,488,1000,1542,310,18730,11,430,264,47193,1103,13,248046,198,248045,74455,198 --max-tokens 32 --max-ctx 128 --ram-gib 6 --vram-gib 2 --preset exact --temp 0 --decode-text
target/debug/m3tis forward-check /home/riels/models/Qwen3.8-Flash-Next-exl3-2.68bpw --tokens 248045,846,198,2523,513,264,10505,8057,13,561,1228,1510,64460,1228,471,79,295,18,187652,52953,63,14107,440,1510,815,57972,15,19,17,20,5491,4021,1423,869,1510,4229,63,303,411,6676,27653,1697,279,1118,2250,10966,488,1000,1542,310,18730,11,430,264,47193,1103,13,248046,198,248045,74455,198 --max-tokens 32 --max-ctx 128 --ram-gib 6 --vram-gib 2 --preset exact --temp 0 --decode-text
```

The monitored supplemental reference run and independent template check used these commands in this checkout. The HF virtual environment contains Transformers 4.57.6. The other Python environment contains exllamav3 1.6.9.

```bash
/home/riels/.venvs/exl3/bin/python tools/qwen4_exp_reference.py /home/riels/models/Qwen3.8-Flash-Next-exl3-2.68bpw target/qwen4-unit3/reference --prompts target/qwen4-unit3/ref-prompts.jsonl --no-hidden --top2
/home/riels/.venvs/exl3/bin/python target/qwen4-unit3/full-head.py
/home/riels/.venvs/exl3/bin/python tools/qwen4_exp_reference.py /home/riels/models/Qwen3.8-Flash-Next-exl3-2.68bpw target/qwen4-unit3/full-head-suite --prompts target/qwen4-unit3/smoke2.jsonl --no-hidden --full-head --top2
/home/riels/.venvs/exl3/bin/python target/qwen4-unit3/boundary-ref.py
cargo test -p m3tis-models unit3_boundary_probe -- --ignored --nocapture
target/qwen4-unit3/hf/bin/python target/qwen4-unit3/chat.py
target/qwen4-unit3/hf/bin/python target/qwen4-unit3/public-verify.py
/home/riels/.venvs/exl3/bin/python target/qwen4-unit3/oracle-check.py
/home/riels/.venvs/exl3/bin/python target/qwen4-unit3/verify-full.py
```

The diagnostic files named above are worktree-local. For the boundary probe, the temporary Rust test was attached to the parity module for one invocation and then removed. In this worktree the exact reproduction is:

```bash
cp crates/m3tis-models/src/qwen4_exp/parity.rs target/qwen4-unit3/parity-before-boundary.rs
cat target/qwen4-unit3/boundary.rs >>crates/m3tis-models/src/qwen4_exp/parity.rs
cargo test -p m3tis-models unit3_boundary_probe -- --ignored --nocapture
cp target/qwen4-unit3/parity-before-boundary.rs crates/m3tis-models/src/qwen4_exp/parity.rs
```

On a fresh checkout, this self-contained Hugging Face check regenerates the token oracle pinned in the CLI test.

```bash
python - <<'PY'
from transformers import AutoTokenizer
from pathlib import Path
path=Path.home()/'models/Qwen3.8-Flash-Next-exl3-2.68bpw'
tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
assert tok.chat_template.strip()==(path/'chat_template.jinja').read_text().strip()
messages=[
    dict(role='user',content='Where is Ottawa?'),
    dict(role='assistant',content='In Ontario.',reasoning_content='It is in Canada.'),
    dict(role='user',content='And Toronto?'),
]
for thinking in (True,False):
    ids=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=thinking)
    print(f'thinking={thinking} count={len(ids)} ids={ids}')
PY
```

Total device memory and temperature were sampled every second, including desktop use. Before/after columns give MiB and °C. Elapsed is the final sample before process exit, including startup and any Cargo work.

| Run | Before | Peak MiB | Peak °C | After | Seconds |
| --- | --- | --- | --- | --- | --- |
| isolated | 2084 61 | 9198 | 61 | 2123 61 | 32.7 |
| isolated-typed | 2084 61 | 9209 | 61 | 2114 61 | 32.7 |
| chained | 2089 61 | 9386 | 63 | 2153 62 | 42.0 |
| chained-attention | 2136 62 | 9385 | 62 | 2142 62 | 38.8 |
| chained-gdn | 2118 60 | 9487 | 63 | 2185 62 | 48.0 |
| chained-f16 | 2084 60 | 9394 | 62 | 2098 61 | 39.8 |
| chained-round | 2175 61 | 9425 | 63 | 2122 62 | 42.9 |
| margins | 2142 60 | 3685 | 61 | 2139 61 | 24.6 |
| full-head | 2098 61 | 3098 | 61 | 2116 61 | 3.1 |
| oracle-full | 2146 61 | 3637 | 61 | 2103 60 | 20.5 |
| boundary-ref | 2103 60 | 3577 | 60 | 2151 60 | 6.1 |
| boundary-engine | 2121 60 | 9181 | 60 | 2107 60 | 20.5 |
| prefill-final | 2088 61 | 9421 | 63 | 2109 61 | 60.3 |
| decode-final | 2190 61 | 9382 | 63 | 2117 62 | 112.3 |
| id0 | 2110 61 | 9323 | 61 | 2170 60 | 33.8 |
| path0 | 2164 60 | 9347 | 61 | 2164 60 | 33.8 |
| id1 | 2146 60 | 9333 | 62 | 2122 61 | 36.9 |
| path1 | 2124 61 | 9314 | 63 | 2088 62 | 33.9 |
| id2 | 2094 62 | 9330 | 62 | 2130 61 | 39.2 |
| path2 | 2110 61 | 9316 | 61 | 2108 60 | 37.1 |
| format-cache | 2168 60 | 2168 | 61 | 2109 60 | 3.1 |
| exl3-ignored | 2109 60 | 2384 | 60 | 2108 60 | 3.1 |
| exl3-standard | 2108 61 | 2398 | 61 | 2150 60 | 3.2 |
| q4-ops | 2126 60 | 2132 | 60 | 2132 60 | 0.0 |
| q35-attention | 2126 60 | 2126 | 60 | 2108 60 | 0.0 |
| tile-reference | 2098 61 | 2147 | 61 | 2147 61 | 0.0 |
| trunk-final | 2125 61 | 5362 | 62 | 2194 62 | 8.2 |
| smoke2-final | 2108 60 | 9183 | 62 | 2118 61 | 46.2 |
| unit3-final | 2112 61 | 9419 | 63 | 2076 62 | 43.9 |
| decode-recheck | 2064 62 | 9379 | 62 | 2170 61 | 69.4 |
