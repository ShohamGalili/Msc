#!/bin/bash

# run from the repo root whatever the current directory is (paths below are relative to it)
cd "$(dirname "$0")/.." || exit 1

# =====================================================================
# --- מקורי: 25 קבצי תרחיש על random-32-32-10, מטפסים בכמות הסוכנים ---
# --- (בהערה כרגע)                                                  ---
# =====================================================================
#
# # הגדרת נתיבי בסיס
# MAP_FILE="assets/random-32-32-10.map"
# SCEN_PREFIX="assets/random-32-32-10.map-scen-random/random-32-32-10-random-"
# SCEN_SUFFIX=".scen"
#
# STEP=10
#
# echo "Starting full benchmark on map: $MAP_FILE"
# echo "=================================================="
#
# # לולאה חיצונית שעוברת על כל 25 הקבצים
# for i in {1..25}; do
#     SCEN_FILE="${SCEN_PREFIX}${i}${SCEN_SUFFIX}"
#
#     # וידוא שהקובץ אכן קיים לפני שמריצים
#     if [ ! -f "$SCEN_FILE" ]; then
#         echo "Scenario file not found: $SCEN_FILE, skipping..."
#         continue
#     fi
#
#     echo ">>> Starting Scenario: $SCEN_FILE"
#
#     N=10
#
#     # הלולאה הפנימית שמטפסת בכמות הסוכנים
#     while true; do
#         echo "    Running N=$N agents..."
#
#         OUTPUT=$(uv run python moving_targets/run_mt.py -m "$MAP_FILE" -i "$SCEN_FILE" -N $N --on-explored skip --restart-on-empty)
#
#         # מדפיסים למסך רק את השורות החשובות
#         echo "$OUTPUT" | grep -E "status|captured|makespan|valid"
#
#         # 1. בדיקה האם האלגוריתם נכשל או חרג מהזמן
#         if ! echo "$OUTPUT" | grep -q "status      : SOLVED"; then
#             echo "    [!] STOPPING: Failed at N=$N for scenario $i."
#             break
#         fi
#
#         # 2. מנגנון הגנה: חילוץ כמות הסוכנים האמיתית שנטענה מהקובץ
#         # לוקח את שורת ה-captured, מפצל לפי התו '/', ולוקח את המספר הימני (Y)
#         ACTUAL_N=$(echo "$OUTPUT" | awk -F'/' '/captured/ {print $2}' | tr -d ' ')
#
#         # 3. בדיקה אם הגענו לסוף הקובץ
#         if [ -n "$ACTUAL_N" ] && [ "$ACTUAL_N" -lt "$N" ]; then
#             echo "    [*] Reached EOF for scenario $i (Max agents: $ACTUAL_N). Moving to next scenario."
#             break
#         fi
#
#         # אם הכל תקין, מעלים את N להרצה הבאה
#         N=$((N + STEP))
#     done
#     echo "--------------------------------------------------"
# done
#
# echo "=================================================="
# echo "Benchmark finished for all 25 scenarios!"
# echo "All results are appended to mt_benchmark_results.csv"


# =====================================================================
# --- בדיקה: כל המפות הקטנות בתיקייה assets/small                    ---
# --- כל זוג map+scen מורץ פעם אחת עם כל הסוכנים שבקובץ ה-scen        ---
# =====================================================================

SMALL_DIR="assets/small"
mkdir -p results
RESULTS_FILE="results/small_benchmark_results.csv"   # סיכום: שורה לכל מפה
DETAIL_FILE="results/small_benchmark_detail.csv"     # הפירוט המלא ש-run_mt.py כותב (nodes, iterations...)
MAX_STEPS=1000   # מספר צעדי זמן מקסימלי לכל מופע
SEED=0           # seed של תנועת המטרות
VERSION_FLAG=""  # דגלים נוספים ל-run_mt.py, למשל "--scratch" (תכנון מחדש מאפס בכל צעד)

# קבצי תוצאות חדשים בכל הרצה (הקודמים נשמרים עם סיומת .bak)
for f in "$RESULTS_FILE" "$DETAIL_FILE"; do
    [ -f "$f" ] && mv "$f" "${f}.bak"
done
echo "instance,size,agents,difficulty,status,captured,all_captured,makespan,valid,result,reason" > "$RESULTS_FILE"

# צבעים לטרמינל (מבוטלים אם הפלט מופנה לקובץ, כדי לא לכתוב קודי צבע לקובץ)
if [ -t 1 ]; then
    C_GREEN=$'\033[32m'; C_BROWN=$'\033[33m'; C_RED=$'\033[31m'; C_RESET=$'\033[0m'
else
    C_GREEN=""; C_BROWN=""; C_RED=""; C_RESET=""
fi

TOTAL=0
SOLVED_CNT=0      # כל הסוכנים תפסו
CORRECT_CNT=0     # result = PASSED (כל הסוכנים תפסו, מסלולים חוקיים)
INVALID_CNT=0     # valid = False (באג: התנגשות / צעד לא חוקי / תפיסה לא אמיתית)
BAD_INPUT_CNT=0   # INVALID_INPUT: המופע עצמו לא חוקי (מטרה קופצת / עוברת דרך מכשול / מטרות מתנגשות)
FAILED_LIST=()

echo "Starting benchmark on all instances in: $SMALL_DIR"
echo "=================================================="

for SCEN_FILE in "$SMALL_DIR"/*.scen; do
    NAME=$(basename "$SCEN_FILE" .scen)
    MAP_FILE="$SMALL_DIR/$NAME.map"

    # וידוא שקובץ המפה קיים
    if [ ! -f "$MAP_FILE" ]; then
        echo "Map file not found: $MAP_FILE, skipping..."
        continue
    fi

    # כמות הסוכנים = מספר השורות בקובץ ה-scen (בלי שורת version)
    N=$(grep -c "\.map" "$SCEN_FILE")

    # גודל ורמת קושי מתוך שם הקובץ: small-3x3-a2-hard-001
    SIZE=$(echo "$NAME" | grep -oE '[0-9]+x[0-9]+' || echo "-")
    DIFF=$(echo "$NAME" | grep -oE 'easy|medium|hard' || echo "-")

    # run_mt.py יוצא עם קוד 1 כשהתוצאה FAILED - זה תקין, ממשיכים למפה הבאה
    OUTPUT=$(uv run python moving_targets/run_mt.py -m "$MAP_FILE" -i "$SCEN_FILE" -N "$N" \
        --max-steps "$MAX_STEPS" -s "$SEED" --csv "$DETAIL_FILE" $VERSION_FLAG 2>&1)

    STATUS=$(echo "$OUTPUT" | awk -F': ' '/^status/ {print $2}' | tr -d ' ')
    CAPTURED=$(echo "$OUTPUT" | awk -F': ' '/^captured/ {print $2}' | tr -d ' ')
    MAKESPAN=$(echo "$OUTPUT" | awk '/^makespan/ {print $3}')
    VALID=$(echo "$OUTPUT" | awk -F': ' '/^valid/ {print $2}' | tr -d ' ')
    # run_mt.py לא מדפיס שורת result - הקביעה נעשית כאן מתוך status + valid:
    #   PASSED = כל הסוכנים תפסו (SOLVED, captured N/N) והמסלולים חוקיים
    #   FAILED = מסלולים לא חוקיים / לא כולם תפסו / קריסה
    if [ -z "$STATUS" ]; then   # הסקריפט קרס ולא הדפיס תוצאה
        STATUS="CRASH"; RESULT="FAILED"
        REASON=$(echo "$OUTPUT" | tail -n 1 | tr ',' ';')
    elif [ "$VALID" != "True" ]; then
        RESULT="FAILED"; REASON="invalid paths"
    elif [ "$STATUS" = "SOLVED" ] && [ "$CAPTURED" = "$N/$N" ]; then
        RESULT="PASSED"; REASON="all targets captured"
    else
        RESULT="FAILED"; REASON="not all targets captured"
    fi

    # 1. האם כל הסוכנים תפסו את המטרות שלהם
    if [ "$STATUS" = "SOLVED" ] && [ "$CAPTURED" = "$N/$N" ]; then
        ALL="YES"; SOLVED_CNT=$((SOLVED_CNT + 1))
    else
        ALL="NO"
    fi
    # 2. האם המסלולים חוקיים (ולידטור עצמאי)
    [ "$VALID" = "False" ] && INVALID_CNT=$((INVALID_CNT + 1))
    # 2b. האם המופע עצמו חוקי (בדיקת תנועות המטרות לפני ההרצה)
    [ "$STATUS" = "INVALID_INPUT" ] && BAD_INPUT_CNT=$((BAD_INPUT_CNT + 1))
    # 3. האם התוצאה נכונה: כל הסוכנים תפסו והמסלולים חוקיים
    if [ "$RESULT" = "PASSED" ]; then
        CORRECT_CNT=$((CORRECT_CNT + 1))
    else
        FAILED_LIST+=("$NAME  [$STATUS, captured $CAPTURED, valid=$VALID]  $REASON")
    fi
    TOTAL=$((TOTAL + 1))

    # צבעים כמו ב-pytest: PASSED ירוק, NO_SOLUTION חום/צהוב (כמו XFAIL), FAILED אדום
    # הריפוד נעשה לפני הצביעה, כדי שקודי הצבע לא ישברו את יישור העמודות
    STATUS_TXT=$(printf "%-13s" "$STATUS")
    RESULT_TXT=$(printf "%-6s" "$RESULT")
    [ "$STATUS" = "NO_SOLUTION" ] && STATUS_TXT="${C_BROWN}${STATUS_TXT}${C_RESET}"
    [ "$STATUS" = "INVALID_INPUT" ] && STATUS_TXT="${C_RED}${STATUS_TXT}${C_RESET}"
    if [ "$RESULT" = "PASSED" ]; then
        RESULT_TXT="${C_GREEN}${RESULT_TXT}${C_RESET}"
    else
        RESULT_TXT="${C_RED}${RESULT_TXT}${C_RESET}"
    fi

    printf "%-34s N=%s  %s captured=%-4s valid=%-5s %s %s\n" \
        "$NAME" "$N" "$STATUS_TXT" "$CAPTURED" "$VALID" "$RESULT_TXT" "($REASON)"

    echo "$NAME,$SIZE,$N,$DIFF,$STATUS,$CAPTURED,$ALL,$MAKESPAN,$VALID,$RESULT,$REASON" >> "$RESULTS_FILE"
done

echo "=================================================="
echo "Instances run              : $TOTAL"
echo "All targets captured       : $SOLVED_CNT/$TOTAL"
echo "Correct result (PASSED)    : $CORRECT_CNT/$TOTAL"
echo "Invalid paths (valid=False): $INVALID_CNT"
echo "Invalid input (instance)   : $BAD_INPUT_CNT"
if [ ${#FAILED_LIST[@]} -gt 0 ]; then
    echo "FAILED instances:"
    for f in "${FAILED_LIST[@]}"; do
        echo "    $f"
    done
fi
echo "Summary per instance : $RESULTS_FILE"
echo "Full detail per run  : $DETAIL_FILE"
