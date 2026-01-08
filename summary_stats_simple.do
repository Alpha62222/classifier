* Simple Summary Statistics Export to Excel
* Run this after loading your data

clear all
set more off

* Create sample marker
egen sample_mark = rowmiss(omega_ai_mean ai_01_share ln_epu_news_Q ///
                           tobinq cf_ta sg_yoy lnatq mlev cashA)
replace sample_mark = (sample_mark == 0)

* Display summary statistics
sum omega_ai_mean ai_01_share ln_epu_news_Q tobinq cf_ta sg_yoy ///
    lnatq mlev cashA if sample_mark == 1, detail

* Export to Excel
putexcel set "summary_statistics.xlsx", replace

* Headers
putexcel A1 = "Variable" B1 = "N" C1 = "Mean" D1 = "SD" E1 = "Min" ///
         F1 = "P25" G1 = "Median" H1 = "P75" I1 = "Max"

* Variable list
local vars "omega_ai_mean ai_01_share ln_epu_news_Q tobinq cf_ta sg_yoy lnatq mlev cashA"
local row = 2

* Loop and export
foreach var of local vars {
    qui sum `var' if sample_mark == 1, detail
    putexcel A`row' = "`var'" B`row' = (r(N)) C`row' = (r(mean)) ///
             D`row' = (r(sd)) E`row' = (r(min)) F`row' = (r(p25)) ///
             G`row' = (r(p50)) H`row' = (r(p75)) I`row' = (r(max))
    local row = `row' + 1
}

display "Export completed: summary_statistics.xlsx"
