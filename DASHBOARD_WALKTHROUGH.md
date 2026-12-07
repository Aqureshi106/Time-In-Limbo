# Time in Limbo class presentation

Aim for **six minutes**. The six active slides frame the research and leave most of the time for the application. The skipped appendix contains detailed results and implementation slides for questions.

| Time | Speaker | What to show |
| --- | --- | --- |
| 0:00–1:10 | Axel | Slides 1–2. Introduce the team, ask the two-year question, and tell the clearly labeled fictional story. |
| 1:10–2:20 | Elhadji | Slides 3–4. Walk through the tech stack, data preparation, and the 830,098-proceeding cohort. |
| 2:20–4:35 | Ashir | Slide 5 and the app. Show the Nationality map, hover at 24 months on **Group duration**, switch to **Custody status**, then open the **Released custody group** outcome view. |
| 4:35–6:00 | Valentina | Show the matched C-index comparison on **Survival model**, then return to slide 6 for the findings and close. |

Axel to Elhadji. “Elhadji, walk us through the cohort behind that question.”

Elhadji to Ashir. “Ashir, show us what we can see in the dashboard.”

Ashir to Valentina. “Valentina, show what the model adds, then bring us back to the takeaways.”

All four presenters should have the deck and the app open, with Overview fully loaded, and be ready to share either tab. Whoever is selected to share keeps control during the talk. Use the spoken cues to switch slides and app views. Rehearse the tab switch and handoffs together. Test the hosted link in a signed-out browser once the app is deployed.

## Five-minute dashboard-only walkthrough

*Open [Time in Limbo](http://localhost:8501) and let the cohort count load before you start. The figures in this script use the October 1, 2026 dashboard extract. The survival model uses its September 30 cutoff.*

### 0:00–0:35 · Overview

*Point to the proceedings count and pause after the opening question.*

“Two years after filing, what share of NYC-area immigration removal proceedings would you expect to still be open?”

“We followed 830,098 proceedings across four courts. About two-thirds were censored. We count a pending case for as long as we could observe it, and we follow a transfer up to the date it moved.”

### 0:35–1:15 · Nationality and the wait

*Open **Nationality**. Hover over Ecuador, then scroll to **What the wait can feel like**.*

“Ecuador is the largest nationality group in this cohort, at about 151,000 proceedings. Venezuela, Colombia, Peru, and China round out the five largest groups. The map shows proceedings filed in these four courts, grouped by recorded nationality.”

“Here’s a fictional illustration. Lucía is an invented respondent from Ecuador. When her daughter brings home a new school calendar, Lucía clips it beside her hearing notice. A whole school year has passed since she first put that notice on the fridge.”

*The page includes four more stories labeled **Fictional illustration**. Read one story aloud to stay on time, and say it is fictional before you begin.*

### 1:15–2:05 · Group duration

*Open **Group duration** with **Court** selected. Hover over the 24-month dots and point to where the curves cross 50%. Then select **Custody status** and hover over the 12-month dots.*

“At two years, the estimated share still open was 83 percent in Newark, 75 percent at 26 Federal Plaza, 47 percent at Broadway, and 46 percent at Varick. At the dashed 50 percent line, Varick reached its median at about 21 months and Federal Plaza at about 54 months.”

“At one year, about 96 percent of proceedings labeled Released were still open, compared with 89 percent of detained proceedings and 83 percent of never-detained proceedings. The curve follows time since filing.”

### 2:05–2:35 · Filing year

*Open **Filing year** and point to the 12-month dots.*

“After one year, an estimated 80 percent of 2022 filings, 84 percent of 2023 filings, and 90 percent of 2024 filings were still open. Some filings from 2025 and 2026 were too recent for this comparison. The mix of courts, custody, and representation can affect the trend.”

### 2:35–3:35 · How cases end

*Open **How cases end**. Start with **By court**, then select **Released custody group**.*

“Broadway and Varick reached their medians within a month of each other, yet their recorded completions looked different. In absentia removal orders made up 34 percent of Broadway’s recorded completions and 22 percent of Varick’s. An in absentia order is issued in the respondent’s absence.”

“Now look at all 47,413 proceedings labeled Released. By the cutoff, 61.2 percent had no recorded completion and 14.8 percent had moved to another court. Among the recorded outcomes were 8,435 removal orders, 1,106 relief grants, and 807 terminations. The extract shows custody status and the completion recorded at these courts. It gives us neither a release date nor the eventual result of a transferred case.”

### 3:35–4:35 · Baseline check and survival model

*Open **Baseline check** and point to the score chart and the detained dot in the calibration chart. Open **Survival model** and point to the score chart, then the attorney row in **Do these effects hold over time?***

“The court baseline scored 0.690 on the C-index, which measures how often it ranks comparable cases in the right order. For detained cases eligible for the one-year check, the custody baseline predicted 95.5 percent would still be open. The observed share was 33.3 percent.”

“Under the model’s decision rule, its court-and-custody baseline scored 0.702. Cox scored 0.720 with court, custody, and attorney status, and 0.737 after adding nationality and language. The model’s estimated attorney decision-rate ratio was 0.20 in the first year and 0.39 later. Longer proceedings have more time to acquire counsel, and attorney status is recorded at extract time.”

### 4:35–5:00 · Close

“Think back to our fictional example, Lucía looking at two school calendars. The gap between courts can span several school years. The Released view also shows how much remains unresolved in these records, with six in ten proceedings lacking a completion by the cutoff.”
