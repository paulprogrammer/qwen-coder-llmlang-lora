"""Hand-written examples for the areas the first LoRA failed on.

Two sources: ITEMS are individual functions (strings, money, stdlib, JSON,
errors, control flow); SHAPES is a grid of column operations over several
record types, so the operation is learned rather than one shape. Every example
must pass its tests, and the holdout filters from build_units apply.

Output: data/synth/targeted.jsonl
"""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for d in ("lib", "scripts"):
    sys.path.insert(0, str(ROOT / d))
from build_units import blocks_of, holdout_functions, is_near_copy  # noqa: E402
from llmharness import run_task  # noqa: E402

# description | code | call => expected; ...
ITEMS = r'''
Write `: is_even:bool n:int` returning 1 when n is divisible by 2, else 0.
: is_even:bool n:int
    = % $ n 2 0
@1 is_even 4 => 1 ;; @1 is_even 7 => 0 ;; @1 is_even -2 => 1
###
Write `: last_digit:int n:int` returning the last decimal digit of a non-negative integer.
: last_digit:int n:int
    % $ n 10
@1 last_digit 1234 => 4 ;; @1 last_digit 7 => 7 ;; @1 last_digit 90 => 0
###
Write `: floor_mod:int a:int b:int` returning the remainder of a divided by b with the sign of b, the way Python's % behaves. llmlang's % truncates, so the sign follows a.
: floor_mod:int a:int b:int
    % + % $ a $ b $ b $ b
@2 floor_mod -7 3 => 2 ;; @2 floor_mod 7 -3 => -2 ;; @2 floor_mod 9 4 => 1
###
Write `: round_up_to:int n:int step:int` returning the smallest multiple of step that is at least n. Both are positive.
: round_up_to:int n:int step:int
    * / + $ n - $ step 1 $ step $ step
@2 round_up_to 13 5 => 15 ;; @2 round_up_to 10 5 => 10 ;; @2 round_up_to 1 8 => 8
###
Write `: wrap_index:int i:int n:int` returning (i + 1) modulo n, the next position in a ring of n slots.
: wrap_index:int i:int n:int
    % + $ i 1 $ n
@2 wrap_index 0 4 => 1 ;; @2 wrap_index 3 4 => 0
###
Write `: hms:str secs:int` formatting a non-negative number of seconds as "H:M:S" without zero padding.
: hms:str secs:int
    L h / $ secs 3600
    L m / % $ secs 3600 60
    sc str $ h sc ":" sc str $ m sc ":" str % $ secs 60
@1 hms 3661 => "1:1:1" ;; @1 hms 59 => "0:0:59" ;; @1 hms 7325 => "2:2:5"
###
Write `: two_digits:str n:int` returning n (0 to 99) as text, with a leading zero when it has one digit.
: two_digits:str n:int
    ? lt $ n 10
        sc "0" str $ n
        str $ n
@1 two_digits 7 => "07" ;; @1 two_digits 42 => "42" ;; @1 two_digits 0 => "00"
###
Write `: first_multiple:int lo:int hi:int k:int` returning the first number from lo to hi inclusive that is divisible by k, or -1 if there is none.
: first_multiple:int lo:int hi:int k:int
    ? gt $ lo $ hi
        -1
        ? = % $ lo $ k 0
            $ lo
            @3 first_multiple + $ lo 1 $ hi $ k
@3 first_multiple 10 20 7 => 14 ;; @3 first_multiple 1 3 5 => -1 ;; @3 first_multiple 9 9 3 => 9
###
Write `: sum_odds:int n:int` returning the sum of the odd numbers from 1 to n inclusive.
: sum_odds:int n:int
    @3 add_odds 1 $ n 0

: add_odds:int i:int n:int acc:int
    ? gt $ i $ n
        $ acc
        @3 add_odds + $ i 2 $ n + $ acc $ i
@1 sum_odds 7 => 16 ;; @1 sum_odds 0 => 0 ;; @1 sum_odds 10 => 25
###
Write `: count_down:str n:int` returning the numbers from n down to 1 separated by single spaces ("3 2 1" for 3), or an empty string when n is less than 1.
: count_down:str n:int
    ? lt $ n 1
        ""
        ? = $ n 1
            "1"
            sc str $ n sc " " @1 count_down - $ n 1
@1 count_down 3 => "3 2 1" ;; @1 count_down 1 => "1" ;; @1 count_down 0 => ""
###
Write `: max_of_three:int a:int b:int c:int` returning the largest of three integers.
: max_of_three:int a:int b:int c:int
    L ab ? gt $ a $ b $ a $ b
    ? gt $ ab $ c $ ab $ c
@3 max_of_three 1 9 4 => 9 ;; @3 max_of_three -3 -7 -5 => -3 ;; @3 max_of_three 2 2 8 => 8
###
Write `: in_range:bool x:int lo:int hi:int` returning 1 when lo <= x <= hi, else 0.
: in_range:bool x:int lo:int hi:int
    ? lt $ x $ lo
        0
        = gt $ x $ hi 0
@3 in_range 5 1 5 => 1 ;; @3 in_range 6 1 5 => 0 ;; @3 in_range 0 1 5 => 0
###
Write `: triangle_kind:str a:int b:int c:int` returning "equilateral", "isosceles", or "scalene" for three side lengths.
: triangle_kind:str a:int b:int c:int
    ? & = $ a $ b = $ b $ c
        "equilateral"
        ? | = $ a $ b | = $ b $ c = $ a $ c
            "isosceles"
            "scalene"
@3 triangle_kind 3 3 3 => "equilateral" ;; @3 triangle_kind 3 4 3 => "isosceles" ;; @3 triangle_kind 3 4 5 => "scalene"
###
Write `: days_in_month:int m:int` returning the days in month m (1 to 12) of a non-leap year, or 0 for any other number.
: days_in_month:int m:int
    ? | lt $ m 1 gt $ m 12
        0
        match $ m 5
            2 28
            4 30
            6 30
            9 30
            11 30
            31
@1 days_in_month 2 => 28 ;; @1 days_in_month 4 => 30 ;; @1 days_in_month 12 => 31 ;; @1 days_in_month 13 => 0
###
Write `: priority_rank:int level:str` returning 3 for "high", 2 for "medium", 1 for "low", and 0 for anything else.
: priority_rank:int level:str
    match $ level 3
        "high" 3
        "medium" 2
        "low" 1
        0
@1 priority_rank "high" => 3 ;; @1 priority_rank "low" => 1 ;; @1 priority_rank "x" => 0
###
Write `: size_label:str n:int` returning "small" for n under 10, "medium" for n under 100, and "large" otherwise. Use early returns.
: size_label:str n:int
    . ? lt $ n 10
        R "small"
        0
    . ? lt $ n 100
        R "medium"
        0
    "large"
@1 size_label 3 => "small" ;; @1 size_label 10 => "medium" ;; @1 size_label 100 => "large"
###
Write `: checked_div:int a:int b:int` returning a divided by b. Panic with "division by zero requested" when b is 0.
: checked_div:int a:int b:int
    ? = $ b 0
        ! "division by zero requested"
        / $ a $ b
@2 checked_div 9 2 => 4 ;; ^ @2 checked_div 9 0 -99 => -99
###
Write `: recover_with:int x:int fallback:int` calling a helper that panics for x above 100 and otherwise returns x + 1; when it panics, return fallback.
: limit_check:int x:int
    ? gt $ x 100
        ! "over the limit"
        + $ x 1

: recover_with:int x:int fallback:int
    ^ @1 limit_check $ x $ fallback
@2 recover_with 5 0 => 6 ;; @2 recover_with 500 -1 => -1
###
Write `: first_char:str s:str` returning the first character of s, or an empty string when s is empty.
: first_char:str s:str
    ss $ s 0 1
@1 first_char "hello" => "h" ;; @1 first_char "" => ""
###
Write `: last_char:str s:str` returning the last character of a non-empty string.
: last_char:str s:str
    ss $ s - sl $ s 1 1
@1 last_char "hello" => "o" ;; @1 last_char "x" => "x"
###
Write `: drop_last:str s:str` returning s without its last character, or an empty string when s is empty.
: drop_last:str s:str
    ? = sl $ s 0
        ""
        ss $ s 0 - sl $ s 1
@1 drop_last "hello" => "hell" ;; @1 drop_last "a" => "" ;; @1 drop_last "" => ""
###
Write `: file_ext:str name:str` returning the text after the first dot in name, or an empty string when there is no dot.
: file_ext:str name:str
    L dot sf $ name "."
    ? lt $ dot 0
        ""
        ss $ name + $ dot 1 - - sl $ name $ dot 1
@1 file_ext "report.pdf" => "pdf" ;; @1 file_ext "README" => "" ;; @1 file_ext "a.b" => "b"
###
Write `: before_marker:str s:str marker:str` returning the part of s before the first occurrence of marker, or all of s when it does not occur.
: before_marker:str s:str marker:str
    L at_pos sf $ s $ marker
    ? lt $ at_pos 0
        $ s
        ss $ s 0 $ at_pos
@2 before_marker "key=value" "=" => "key" ;; @2 before_marker "plain" "=" => "plain" ;; @2 before_marker "=x" "=" => ""
###
Write `: contains_text:bool s:str part:str` returning 1 when part occurs anywhere in s, else 0.
: contains_text:bool s:str part:str
    = lt sf $ s $ part 0 0
@2 contains_text "invoice 42" "42" => 1 ;; @2 contains_text "abc" "z" => 0
###
Write `: ends_in:bool s:str tail:str` returning 1 when s ends with tail, else 0.
: ends_in:bool s:str tail:str
    ? lt sl $ s sl $ tail
        0
        = ss $ s - sl $ s sl $ tail sl $ tail $ tail
@2 ends_in "photo.png" ".png" => 1 ;; @2 ends_in "png" ".png" => 0 ;; @2 ends_in "a" "a" => 1
###
Write `: second_field:str row:str` returning the second pipe-separated field of row.
: second_field:str row:str
    sp $ row "|" 1
@1 second_field "a|b|c" => "b" ;; @1 second_field "x||z" => ""
###
Write `: url_host:str url:str` returning the host part of a URL such as "https://example.com/path".
: url_host:str url:str
    sp $ url "/" 2
@1 url_host "https://example.com/path" => "example.com" ;; @1 url_host "http://a.b" => "a.b"
###
Write `: initials:str first:str last:str` returning the first letter of each name followed by a dot, such as "A.L.".
: initials:str first:str last:str
    sc ss $ first 0 1 sc "." sc ss $ last 0 1 "."
@2 initials "Ada" "Lovelace" => "A.L." ;; @2 initials "B" "C" => "B.C."
###
Write `: full_name:str first:str last:str` returning "last, first".
: full_name:str first:str last:str
    sc $ last sc ", " $ first
@2 full_name "Ada" "Lovelace" => "Lovelace, Ada"
###
Write `: digits_only:str s:str` returning s with every character that is not a digit removed.
: digits_only:str s:str
    @3 keep_digits $ s 0 ""

: keep_digits:str s:str i:int out:str
    ? = $ i sl $ s
        $ out
        L ch ss $ s $ i 1
        ? sr $ ch "[0-9]"
            @3 keep_digits $ s + $ i 1 sc $ out $ ch
            @3 keep_digits $ s + $ i 1 $ out
@1 digits_only "(303) 555-01" => "30355501" ;; @1 digits_only "abc" => "" ;; @1 digits_only "" => ""
###
Write `: longest_run:int s:str` returning the length of the longest run of one repeated character in s.
: longest_run:int s:str
    @4 scan_run $ s 0 0 0

: scan_run:int s:str i:int run:int best:int
    ? = $ i sl $ s
        $ best
        L same_ch ? = $ i 0 0 = ss $ s $ i 1 ss $ s - $ i 1 1
        L run2 ? $ same_ch + $ run 1 1
        @4 scan_run $ s + $ i 1 $ run2 ? gt $ run2 $ best $ run2 $ best
@1 longest_run "aabbbc" => 3 ;; @1 longest_run "" => 0 ;; @1 longest_run "xyz" => 1
###
Write `: mask_tail:str s:str` returning a string of asterisks as long as s minus 4, followed by the last 4 characters of s. s has at least 4 characters.
: mask_tail:str s:str
    L hidden - sl $ s 4
    sc @1 stars $ hidden ss $ s $ hidden 4

: stars:str n:int
    ? = $ n 0
        ""
        sc "*" @1 stars - $ n 1
@1 mask_tail "12345678" => "****5678" ;; @1 mask_tail "1234" => "1234"
###
Write `: is_blank:bool s:str` returning 1 when s is empty or contains only spaces, else 0.
: is_blank:bool s:str
    sr $ s "^ *$"
@1 is_blank "   " => 1 ;; @1 is_blank "" => 1 ;; @1 is_blank " a " => 0
###
Write `: looks_like_email:bool s:str` returning 1 when s has one or more non-space, non-@ characters, an @, more such characters, a dot, and more such characters.
: looks_like_email:bool s:str
    sr $ s "^[^@ ]+@[^@ ]+[.][^@ ]+$"
@1 looks_like_email "a@b.co" => 1 ;; @1 looks_like_email "a@b" => 0 ;; @1 looks_like_email "a b@c.d" => 0
###
Write `: to_lower:str s:str` returning s in lowercase, using the standard library.
I str fold

: to_lower:str s:str
    @2 fold $ s 1
@1 to_lower "HeLLo" => "hello" ;; @1 to_lower "abc" => "abc"
###
Write `: matches_loosely:bool a:str b:str` returning 1 when a and b are equal ignoring both case and accents, using the standard library.
I str eq_flat

: matches_loosely:bool a:str b:str
    @2 eq_flat $ a $ b
@2 matches_loosely "CAFÉ" "cafe" => 1 ;; @2 matches_loosely "tea" "cafe" => 0
###
Write `: char_code:int s:str` returning the byte value of the first character of a non-empty string.
I bytes from_str
I bytes at

: char_code:int s:str
    @2 at @1 from_str $ s 0
@1 char_code "A" => 65 ;; @1 char_code "0" => 48
###
Write `: is_upper_letter:bool ch:str` returning 1 when the single character ch is an ASCII uppercase letter, else 0.
: is_upper_letter:bool ch:str
    sr $ ch "^[A-Z]$"
@1 is_upper_letter "Q" => 1 ;; @1 is_upper_letter "q" => 0 ;; @1 is_upper_letter "7" => 0
###
Write `: byte_sum:int s:str` returning the sum of the byte values of s.
I bytes from_str
I bytes at
I bytes len

: byte_sum:int s:str
    L b @1 from_str $ s
    @3 add_bytes $ b 0 0

: add_bytes:int b:bytes i:int acc:int
    ? = $ i @1 len $ b
        $ acc
        @3 add_bytes $ b + $ i 1 + $ acc @2 at $ b $ i
@1 byte_sum "AB" => 131 ;; @1 byte_sum "" => 0
###
Write `: to_hex:str s:str` returning the hexadecimal encoding of the bytes of s, using the standard library.
I bytes from_str
I bytes hex

: to_hex:str s:str
    @1 hex @1 from_str $ s
@1 to_hex "hi" => "6869" ;; @1 to_hex "" => ""
###
Write `: basic_token:str user:str pass:str` returning the base64 encoding of "user:pass" using the standard library.
I bytes from_str
I bytes b64

: basic_token:str user:str pass:str
    @1 b64 @1 from_str sc $ user sc ":" $ pass
@2 basic_token "a" "b" => "YTpi"
###
Write `: port_of:int addr:str` returning the port number from text such as "localhost:8080", using the standard library to convert it.
I num int

: port_of:int addr:str
    @1 int sp $ addr ":" 1
@1 port_of "localhost:8080" => 8080 ;; @1 port_of "h:1" => 1
###
Write `: is_int_text:bool s:str` returning 1 when s is an optional minus sign followed by digits, else 0.
: is_int_text:bool s:str
    sr $ s "^-?[0-9]+$"
@1 is_int_text "-12" => 1 ;; @1 is_int_text "1.5" => 0 ;; @1 is_int_text "" => 0
###
Write `: add_text_numbers:int a:str b:str` converting two decimal strings to integers with the standard library and returning their sum.
I num int

: add_text_numbers:int a:str b:str
    + @1 int $ a @1 int $ b
@2 add_text_numbers "12" "30" => 42 ;; @2 add_text_numbers "-5" "5" => 0
###
Write `: version_minor:int v:str` returning the middle number of a version string such as "2.14.1".
I num int

: version_minor:int v:str
    @1 int sp $ v "." 1
@1 version_minor "2.14.1" => 14 ;; @1 version_minor "1.0.9" => 0
###
Write `: parse_failed:bool s:str` returning 1 when the standard library cannot convert s to an integer, else 0. Clear the error state first.
I num int
I err code
I err clear

: parse_failed:bool s:str
    . @0 clear
    . @1 int $ s
    = = @0 code 0 0
@1 parse_failed "zz" => 1 ;; @1 parse_failed "15" => 0
###
Write `: triple:money m:money` returning m multiplied by three.
: triple:money m:money
    * $ m 3
@1 triple 💰1.50 => 💰4.50 ;; @1 triple 💰0 => 💰0
###
Write `: balance_after:money bal:money debit:money` returning bal minus debit as money.
: balance_after:money bal:money debit:money
    💰- $ bal $ debit
@2 balance_after 💰100.00 💰25.50 => 💰74.50 ;; @2 balance_after 💰1 💰2.5 => 💰-1.5
###
Write `: with_shipping:money subtotal:money` returning subtotal plus a flat 💰4.99 shipping charge, waived when subtotal is 💰50.00 or more.
: with_shipping:money subtotal:money
    ? lt $ subtotal 💰50.00
        💰+ $ subtotal 💰4.99
        $ subtotal
@1 with_shipping 💰10.00 => 💰14.99 ;; @1 with_shipping 💰50.00 => 💰50.00
###
Write `: simple_interest:money principal:money rate:money years:int` returning principal times rate times years, using exact money arithmetic (rate 💰0.05 means 5%).
: simple_interest:money principal:money rate:money years:int
    * 💰* $ principal $ rate $ years
@3 simple_interest 💰1000.00 💰0.05 3 => 💰150.00 ;; @3 simple_interest 💰200.00 💰0.10 1 => 💰20.00
###
Write `: average_pair:money a:money b:money` returning the money average of a and b.
: average_pair:money a:money b:money
    💰/ 💰+ $ a $ b 💰2
@2 average_pair 💰1.00 💰2.00 => 💰1.50 ;; @2 average_pair 💰5 💰5 => 💰5
###
Write `: larger_amount:money a:money b:money` returning the larger of two money amounts.
: larger_amount:money a:money b:money
    ? gt $ a $ b $ a $ b
@2 larger_amount 💰1.10 💰1.09 => 💰1.10 ;; @2 larger_amount 💰0 💰3 => 💰3
###
Write `: price_tag:str name:str price:money` returning name, a colon, a space, and the price formatted with four decimals, such as "tea: 2.5000".
: price_tag:str name:str price:money
    sc $ name sc ": " 💰str $ price
@2 price_tag "tea" 💰2.5 => "tea: 2.5000"
###
Write `: parse_amount:money s:str` converting text such as "19.50" to money with the standard library.
I num money

: parse_amount:money s:str
    @1 money $ s
@1 parse_amount "19.50" => 💰19.50 ;; @1 parse_amount "3" => 💰3
###
Write `: to_eur:money usd:money rate:f64` converting usd to a float, multiplying by rate, and converting the result back to money with the standard library.
I num to_float
I num to_money

: to_eur:money usd:money rate:f64
    @1 to_money * @1 to_float $ usd $ rate
@2 to_eur 💰10.00 0.5 => 💰5.00
###
Write `: tip_for:money bill:money` returning a 20% tip on bill as exact money.
: tip_for:money bill:money
    💰* $ bill 💰0.20
@1 tip_for 💰50.00 => 💰10.00 ;; @1 tip_for 💰0 => 💰0
###
Write `: is_overdrawn:bool bal:money` returning 1 when the money balance is below zero, else 0.
: is_overdrawn:bool bal:money
    lt $ bal 💰0
@1 is_overdrawn 💰-0.01 => 1 ;; @1 is_overdrawn 💰0 => 0
###
Write `: late_charge:money amount:money days:int` returning 💰0 when days is 0 or less, otherwise 💰1.25 for each day late, capped at amount.
: late_charge:money amount:money days:int
    ? lt $ days 1
        💰0
        L fee * 💰1.25 $ days
        ? gt $ fee $ amount $ amount $ fee
@2 late_charge 💰10.00 3 => 💰3.75 ;; @2 late_charge 💰2.00 9 => 💰2.00 ;; @2 late_charge 💰2.00 0 => 💰0
###
Write `: compound:money bal:money rate:money years:int` returning bal after adding bal times rate once per year for the given number of years.
: compound:money bal:money rate:money years:int
    ? = $ years 0
        $ bal
        @3 compound 💰+ $ bal 💰* $ bal $ rate $ rate - $ years 1
@3 compound 💰100.00 💰0.10 2 => 💰121.00 ;; @3 compound 💰100.00 💰0.10 0 => 💰100.00
###
Write `: json_int_field:int js:str key:str` parsing js as a JSON object and returning the integer stored under key, using the standard library.
I json parse
I json get_int

: json_int_field:int js:str key:str
    L doc @1 parse $ js
    @2 get_int $ doc $ key
@2 json_int_field "{\"n\":7}" "n" => 7
###
Write `: json_city:str js:str` returning the "city" string of the object stored under "address" in the JSON text js.
I json parse
I json get_obj
I json get_str

: json_city:str js:str
    L doc @1 parse $ js
    @2 get_str @2 get_obj $ doc "address" "city"
@1 json_city "{\"address\":{\"city\":\"Denver\"}}" => "Denver"
###
Write `: json_count:int js:str key:str` returning how many elements the JSON array stored under key has.
I json parse
I json get_arr
I json arr_len

: json_count:int js:str key:str
    L doc @1 parse $ js
    @1 arr_len @2 get_arr $ doc $ key
@2 json_count "{\"xs\":[1,2,3]}" "xs" => 3
###
Write `: json_sum_field:int js:str` parsing a JSON object whose "items" array holds objects with an integer "n", and returning the sum of n.
I json parse
I json get_arr
I json arr_len
I json arr_get
I json get_int

: json_sum_field:int js:str
    L doc @1 parse $ js
    L arr @2 get_arr $ doc "items"
    @4 add_n $ arr 0 @1 arr_len $ arr 0

: add_n:int arr:handle i:int n:int acc:int
    ? = $ i $ n
        $ acc
        @4 add_n $ arr + $ i 1 $ n + $ acc @2 get_int @2 arr_get $ arr $ i "n"
@1 json_sum_field "{\"items\":[{\"n\":4},{\"n\":5}]}" => 9 ;; @1 json_sum_field "{\"items\":[]}" => 0
'''

# Shape name, (text field, int field, money field), three rows, singular noun.
SHAPES = [
    ("Track", "title", "plays", "fee", [("intro", 50, "1.50"), ("solo", 150, "2.25"), ("outro", 20, "0.75")], "track"),
    ("Employee", "badge", "hours", "rate", [("E1", 40, "21.00"), ("E2", 12, "35.50"), ("E3", 55, "18.25")], "employee"),
    ("Shipment", "code", "weight", "cost", [("S-9", 7, "12.00"), ("S-4", 90, "88.10"), ("S-7", 33, "40.05")], "shipment"),
    ("Book", "isbn", "pages", "cover", [("b1", 320, "9.99"), ("b2", 88, "4.50"), ("b3", 700, "30.00")], "book"),
    ("Sensor", "tag", "reading", "budget", [("t1", -4, "5.00"), ("t2", 19, "7.00"), ("t3", 3, "6.00")], "sensor"),
    ("Ticket", "seat", "row_no", "face", [("A1", 1, "55.00"), ("A2", 14, "35.00"), ("A3", 9, "80.00")], "ticket"),
]


def shape_items():
    out = []
    for si, (sh, t, n, m, rows, noun) in enumerate(SHAPES):
        decl = f"# {sh} {t}:str {n}:int {m}:money"
        plural, v = noun + "s", "made"
        mk = [f"    L d N {sh} {len(rows)}"]
        for i, (a, b, c) in enumerate(rows):
            mk += [f'    . S $ d {t} {i} "{a}"', f"    . S $ d {n} {i} {b}", f"    . S $ d {m} {i} 💰{c}"]
        make = f": zz_make:{sh}\n" + "\n".join(mk) + "\n    > d\n"
        nums = [r[1] for r in rows]
        cut = sorted(nums)[1]
        cents = [round(float(r[2]) * 10000) for r in rows]
        tot = sum(cents)
        money = f"💰{tot // 10000}.{tot % 10000:04d}"
        intro = f"Declare the shape `{decl}` exactly as written, then write "

        def add(desc, code, checks):
            out.append({"prompt": intro + desc, "code": f"{decl}\n\n{code}", "raw": make, "checks": checks})

        def fold(name, ret, init, step, desc, want, extra="", cargs=""):
            args = f"{plural}:{sh}{extra}"
            pas = "".join(f" $ {x.split(':')[0]}" for x in extra.split())
            k = 2 + len(extra.split())
            add(f"`: {name}:{ret} {args}` returning {desc}.",
                f": {name}:{ret} {args}\n    @{k + 1} {name}_from $ {plural}{pas} 0 {init}\n\n"
                f": {name}_from:{ret} {args} i:int acc:{ret}\n    ? = $ i sl $ {plural}\n        $ acc\n"
                f"        @{k + 1} {name}_from $ {plural}{pas} + $ i 1 {step}\n",
                [(f"@{k - 1} {name} @0 zz_make{cargs}", want)])

        g_n, g_t, g_m = (f"G $ {plural} {f} $ i" for f in (n, t, m))
        fold(f"sum_{n}", "int", "0", f"+ $ acc {g_n}", f"the sum of the {n} column", str(sum(nums)))
        fold(f"sum_{m}", "money", "💰0", f"💰+ $ acc {g_m}", f"the exact money total of the {m} column", money)
        fold(f"count_{n}_over", "int", "0", f"+ $ acc gt {g_n} $ cut", f"how many {plural} have {n} greater than cut",
             str(sum(x > cut for x in nums)), " cut:int", f" {cut}")
        fold(f"list_{t}", "str", '""', f'sc $ acc sc {g_t} ";"', f"every {t} in row order, each followed by a semicolon",
             '"' + "".join(r[0] + ";" for r in rows) + '"')
        fold(f"lowest_{n}", "int", f"G $ {plural} {n} 0", f"? lt {g_n} $ acc {g_n} $ acc",
             f"the smallest {n}; the instance has at least one row", str(min(nums)))
        add(f"`: find_{noun}:int {plural}:{sh} key:str` returning the row index of the first {noun} whose {t} equals key, or -1.",
            f": find_{noun}:int {plural}:{sh} key:str\n    @3 find_{noun}_from $ {plural} $ key 0\n\n"
            f": find_{noun}_from:int {plural}:{sh} key:str i:int\n    ? = $ i sl $ {plural}\n        -1\n"
            f"        ? = {g_t} $ key\n            $ i\n            @3 find_{noun}_from $ {plural} $ key + $ i 1\n",
            [(f'@2 find_{noun} @0 zz_make "{rows[2][0]}"', "2"), (f'@2 find_{noun} @0 zz_make "none"', "-1")])
        add(f"`: raise_{n}:{sh} {plural}:{sh}` returning a new {sh} instance whose {n} column is increased by {si + 2} in every row. Use `map`.",
            f": add_{si + 2}:int x:int\n    + $ x {si + 2}\n\n: raise_{n}:{sh} {plural}:{sh}\n    map $ {plural} \"{n}\" add_{si + 2}\n",
            [(f"G @1 raise_{n} @0 zz_make {n} 1", str(nums[1] + si + 2))])
        add(f"`: only_{noun}_over:{sh} {plural}:{sh}` returning only the rows whose {n} is greater than {cut}. Use `flt`; its predicate takes every field in order.",
            f": keeps_{noun}:bool {t}:str {n}:int {m}:money\n    gt $ {n} {cut}\n\n: only_{noun}_over:{sh} {plural}:{sh}\n    flt $ {plural} keeps_{noun}\n",
            [(f"sl @1 only_{noun}_over @0 zz_make", str(sum(x > cut for x in nums)))])
        add(f"`: one_{noun}:{sh} {t}:str {n}:int {m}:money` returning a one-row {sh} instance holding the three arguments.",
            f": one_{noun}:{sh} {t}:str {n}:int {m}:money\n    L {v} N {sh} 1\n    . S $ {v} {t} 0 $ {t}\n"
            f"    . S $ {v} {n} 0 $ {n}\n    . S $ {v} {m} 0 $ {m}\n    > {v}\n",
            [(f'G @3 one_{noun} "q" 5 💰2 {n} 0', "5"), (f'G @3 one_{noun} "q" 5 💰2 {t} 0', '"q"')])
        add(f"`: {noun}_json:str {plural}:{sh} i:int` returning row i serialized as a JSON object.",
            f": {noun}_json:str {plural}:{sh} i:int\n    jpo $ {plural} $ i\n",
            [(f"lt sf @2 {noun}_json @0 zz_make 1 \"\\\"{rows[1][0]}\\\"\" 0", "0")])
        add(f"`: {plural}_json:str {plural}:{sh}` returning all rows serialized as a JSON array of objects.",
            f": {plural}_json:str {plural}:{sh}\n    jpa $ {plural}\n",
            [(f"ss @1 {plural}_json @0 zz_make 0 2", '"[{"')])
        add(f"`: describe_{noun}:str {plural}:{sh} i:int` returning the {t} of row i, a space, its {n}, a space, and its {m} formatted as money text.",
            f": describe_{noun}:str {plural}:{sh} i:int\n    sc G $ {plural} {t} $ i sc \" \" sc str G $ {plural} {n} $ i sc \" \" 💰str G $ {plural} {m} $ i\n",
            [(f"@2 describe_{noun} @0 zz_make 0", f'"{rows[0][0]} {nums[0]} {cents[0] // 10000}.{cents[0] % 10000:04d}"')])
        add(f"`: clear_{n}:int {plural}:{sh} i:int` setting {n} to 0 in every row from index i to the end, then returning the row count.",
            f": clear_{n}:int {plural}:{sh} i:int\n    ? = $ i sl $ {plural}\n        $ i\n        . S $ {plural} {n} $ i 0\n"
            f"          @2 clear_{n} $ {plural} + $ i 1\n",
            [(f"@2 clear_{n} @0 zz_make 0", str(len(rows)))])
    return out


def main() -> int:
    items = []
    for chunk in ITEMS.strip().split("\n###\n"):
        lines = chunk.strip().split("\n")
        checks = [tuple(x.strip() for x in c.split(" => ")) for c in lines[-1].split(" ;; ")]
        items.append({"prompt": lines[0], "code": "\n".join(lines[1:-1]) + "\n", "raw": "", "checks": checks})
    items += shape_items()
    names, bodies = holdout_functions()

    def check(it):
        r = run_task(it["code"] + "\n" + it["raw"], {"cases": it["checks"]})
        fns = [b for b in blocks_of(it["code"]) if b["kind"] == "fn"]
        clash = [b["name"] for b in fns if b["name"] in names or is_near_copy(b["text"], bodies)]
        return r, clash

    kept, bad, clashes = [], 0, []
    with ThreadPoolExecutor(6) as ex:
        for i, (it, (r, clash)) in enumerate(zip(items, ex.map(check, items))):
            name = re.search(r"`: (\w+):", it["prompt"])[1]
            if not r.passed:
                bad += 1
                print(f"BAD {name}: {r.error[:220]}")
            elif clash:
                clashes.append(name)
            else:
                kept.append({"id": f"tgt-{i}-{name}", "name": name, "prompt": it["prompt"], "code": it["code"]})
    out = ROOT / "data" / "synth" / "targeted.jsonl"
    out.write_text("".join(json.dumps(k, ensure_ascii=False) + "\n" for k in kept))
    print(f"{len(kept)} kept, {bad} failed, {len(clashes)} dropped for holdout overlap: {clashes}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
