* ==============================================================================
* Summary Statistics Table Generation
* ==============================================================================
* This script generates summary statistics for the specified variables
* and exports them to Excel
* ==============================================================================

clear all
set more off

* ==============================================================================
* 1. Create sample marker based on non-missing values
* ==============================================================================

* Generate sample marker: equals 1 if all variables are non-missing
egen sample_mark = rowmiss(omega_ai_mean ai_01_share ln_epu_news_Q ///
                           tobinq cf_ta sg_yoy lnatq mlev cashA)
replace sample_mark = (sample_mark == 0)

* ==============================================================================
* 2. Display summary statistics
* ==============================================================================

* Display detailed summary statistics for the sample
sum omega_ai_mean ai_01_share ln_epu_news_Q tobinq cf_ta sg_yoy lnatq mlev cashA ///
    if sample_mark == 1, detail

* ==============================================================================
* 3. Generate summary statistics table for Excel export
* ==============================================================================

* Define variable list
local varlist "omega_ai_mean ai_01_share ln_epu_news_Q tobinq cf_ta sg_yoy lnatq mlev cashA"

* Create matrix to store results
matrix sumstats = J(9, 8, .)
matrix rownames sumstats = omega_ai_mean ai_01_share ln_epu_news_Q tobinq cf_ta sg_yoy lnatq mlev cashA
matrix colnames sumstats = N Mean SD Min P25 Median P75 Max

* Loop through variables and calculate statistics
local row = 1
foreach var of local varlist {
    quietly summarize `var' if sample_mark == 1, detail
    matrix sumstats[`row', 1] = r(N)
    matrix sumstats[`row', 2] = r(mean)
    matrix sumstats[`row', 3] = r(sd)
    matrix sumstats[`row', 4] = r(min)
    matrix sumstats[`row', 5] = r(p25)
    matrix sumstats[`row', 6] = r(p50)
    matrix sumstats[`row', 7] = r(p75)
    matrix sumstats[`row', 8] = r(max)
    local row = `row' + 1
}

* Display the matrix
matrix list sumstats

* ==============================================================================
* 4. Export to Excel
* ==============================================================================

* Method 1: Using putexcel (Stata 13+)
putexcel set "summary_statistics.xlsx", replace

* Write headers
putexcel A1 = "Variable"
putexcel B1 = "N"
putexcel C1 = "Mean"
putexcel D1 = "Std. Dev."
putexcel E1 = "Min"
putexcel F1 = "P25"
putexcel G1 = "Median"
putexcel H1 = "P75"
putexcel I1 = "Max"

* Write variable names and statistics
local row = 2
foreach var of local varlist {
    putexcel A`row' = "`var'"
    quietly summarize `var' if sample_mark == 1, detail
    putexcel B`row' = (r(N))
    putexcel C`row' = (r(mean))
    putexcel D`row' = (r(sd))
    putexcel E`row' = (r(min))
    putexcel F`row' = (r(p25))
    putexcel G`row' = (r(p50))
    putexcel H`row' = (r(p75))
    putexcel I`row' = (r(max))
    local row = `row' + 1
}

* ==============================================================================
* 5. Alternative: Export using outreg2 or estout (if installed)
* ==============================================================================

* Uncomment if you have outreg2 installed:
* preserve
* keep if sample_mark == 1
* outreg2 using "summary_statistics_alt.xls", replace sum(detail) ///
*     keep(omega_ai_mean ai_01_share ln_epu_news_Q tobinq cf_ta sg_yoy lnatq mlev cashA)
* restore

* ==============================================================================
* 6. Alternative: Export using estpost and esttab (if installed)
* ==============================================================================

* Uncomment if you have estpost and esttab installed:
* estpost summarize omega_ai_mean ai_01_share ln_epu_news_Q tobinq cf_ta ///
*     sg_yoy lnatq mlev cashA if sample_mark == 1, detail
* esttab using "summary_statistics_estpost.csv", replace ///
*     cells("count mean sd min p25 p50 p75 max") ///
*     label title("Summary Statistics")

display _newline
display "Summary statistics exported to: summary_statistics.xlsx"
display "Sample size: " r(N)

* End of script
