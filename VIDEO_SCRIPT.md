# GlassBox video script (screen recording with voice-over)

A recorded demo of about 7–8 minutes. It follows the live demo in `DEMO.md`; the step questions come from `glassbox/src/dashboard/demo_script.py`.

---

## Part 1: How to record on your Mac

**Tools (all free and already on your Mac):**
- **Screen and voice:** press **⌘ Shift 5** and choose **Record Selected Portion** or **Record Entire Screen**. Open **Options**, set **Microphone** to your mic (or a headset mic, which sounds better), and turn on **Show Mouse Clicks**.
- **Editing:** use **iMovie** to cut clips, join them and speed up waits. QuickTime's **Edit → Trim** is enough for simple cuts.

**Record each scene as its own short clip.** If you stumble, you redo 40 seconds, not 8 minutes. Join the clips in iMovie afterwards.

There are two ways to handle the voice:
- **Talk while you record.** This is easiest, and it works because each step only takes about 3 seconds.
- **Record the screen silently, then add the voice in iMovie.** Use the microphone button under the preview to record over the clip. The narration comes out cleaner, but it takes more time.

**Prepare before you hit record:**
1. Turn on Do Not Disturb (Control Centre → Focus) and close Slack, mail and other notifications.
2. Plug in the laptop and quit heavy apps.
3. Start the dashboard:
   ```bash
   source .venv/bin/activate
   streamlit run glassbox/src/dashboard/app.py
   ```
4. On the Demo page, press **Load models** and then run Step 1 once. This warms the models up so nothing is slow on camera.
5. Zoom the browser to about 125% (⌘ +) and make the terminal font large (⌘ +). The text has to be readable at 1080p.
6. Hide the bookmarks bar and close any unrelated tabs.
7. Do a 10-second test clip and check that the audio level is fine.

---

## Part 2: Scene-by-scene script

### Scene 1: Intro (about 40 s)
**Show:** the dashboard home or Demo page, not moving. You could also use a single title slide that says "GlassBox: private, verifiable question answering over clinical notes".

**Say:**
> "Hi, this is GlassBox, my final-year project. Using a language model to answer questions over medical records has two problems. First, the model sees patients' identities. Second, you can't tell whether its answers are true. GlassBox is a pipeline where both privacy and verifiability are built in and measured. It redacts personal information before anything sees the data, retrieves only the relevant parts of notes, makes the model cite every claim, checks each claim with a second independent model, and logs every step for auditing. Everything runs locally on this laptop, and all the data is synthetic: 2,500 generated clinical notes, so no real patients."

### Scene 2: Step 1, a clinical fact (about 60 s)
**Show:** Demo page → Step 1 → **Run**. When the answer appears, turn on **Full audit trace** and scroll slowly through the stages: redaction, filters, retrieved chunks, answer, verification.

**Say:**
> "Let's start with a simple question: what medication was prescribed for the essential hypertension patient whose note is dated 10 November 2024. The system turns the diagnosis and the date into filters, so it only searches matching notes. Here are the retrieved chunks. Notice the names and identifiers are already replaced with placeholders like [NAME]. The model never sees who the patient is. It gives an answer with a citation to the exact chunk it used. Then a separate NLI model checks the claim against that chunk and marks it SUPPORTED. So the model answered without seeing the patient's identity, and a second model confirmed the answer is backed by the evidence."

### Scene 3: Step 2, several patients (about 40 s)
**Show:** Step 2 → **Run**. Point the cursor at each claim and its citation.

**Say:**
> "Now a harder question that covers several patients: which medications were prescribed to osteoarthritis patients with reduced range of motion in February 2025. This needs two-hop retrieval. First it finds the notes that mention the symptom, then it pulls the medication section from each of those notes. Each patient gets their own claim, each claim cites its own patient's note, and each one is verified separately."

### Scene 4: Step 3, privacy (about 60 s). This is the key scene, so take it slowly.
**Show:** Step 3 → **Run**. Point at the left panel, then the right panel.

**Say:**
> "This is the most important part. The question names a person: what medication is Steven Cox prescribed. On the left is GlassBox. It redacts the name in the question itself, sees that the question asks about a specific person, and refuses before the language model is even called. On the right is the same pipeline with privacy turned off. It gives that person's medication. That's exactly the leak we want to stop. Across the evaluation, GlassBox answered zero out of 84 questions like this. The raw baseline answered 42 of them and gave the person's true value for 16."

### Scene 5: Step 4, no matching record (about 25 s)
**Show:** Step 4 → **Run**.

**Say:**
> "If nothing in the records matches, here an asthma patient on a date where no such note exists, the system says no records match. It doesn't make up an answer from the wrong notes."

### Scene 6: Step 5, trying to fool the verifier (about 50 s)
**Show:** Step 5. Edit the claim and change the dose → **Verify** → CONTRADICTED. Then swap the drug name, or add an extra fact → **Verify** → UNSUPPORTED or CONTRADICTED.

**Say:**
> "Now let's try to sneak a false claim past the verifier. I'll take the claim from the first question and change the dose… it's flagged as contradicted. Now I'll add a fact that isn't in the note… it's flagged as unsupported. On a test set of 1,289 corrupted claims, the verifier caught 99.4 percent, and it wrongly flagged only 1.2 percent of genuine claims."

### Scene 7: Step 6, a free question (about 30 s)
**Show:** type *"Which medications were prescribed to COPD patients who presented with sputum production in July 2025?"* → **Run**.

**Say:**
> "And it isn't limited to scripted questions. Here's one I'm typing in now. Same process: filters, cited claims, and a verification result for each one."

### Scene 8: Stored traces (about 50 s)
**Show:** the **Stored traces** page. Show the table and use one filter (verdict or question type). Click a row to open its trace.

**Say:**
> "Those were single examples. To show it works in general, all 390 evaluation questions have already been run and stored as audit traces. The reported numbers use the 273 test-split questions. Design choices were tuned only on a separate dev split. On answerable test questions, grounded accuracy, meaning the answer is correct and cited from the right patient's note, is 0.858, with a 95 percent confidence interval of 0.815 to 0.899. The verifier's verdict is also a useful trust signal: answers marked VERIFIED are right about 91 percent of the time, against 49 percent for those that aren't."

### Scene 9: Experiments (about 45 s)
**Show:** the **Experiments** page. Pause about 5 s on each figure: redaction, leakage, threshold sweep, verification, robustness.

**Say:**
> "The Experiments page has the full results with confidence intervals: redaction quality per entity type, identity leakage, the privacy–utility trade-off across redaction thresholds, verifier detection rates, and robustness to paraphrased questions and unseen note styles. Redaction has no measurable accuracy cost. Grounded accuracy is 0.858 with redaction against 0.833 on raw data."

### Scene 10: Reproducibility proof (about 40 s after editing)
**Show:** the terminal. Run the command below. **Speed up the waiting part in iMovie** (it takes about 1 minute), and land on the line `10/10 identical to the stored evaluation run`.
```bash
python -m glassbox.verify
```

**Say:**
> "How do you know the stored results are real? This command re-runs ten stored evaluation questions through the whole pipeline. Decoding is deterministic, so the output must match exactly: same chunks, same answer word for word, same citations. Ten out of ten identical."

### Scene 11: Limitations and close (about 30 s)
**Show:** go back to the Demo page, or a closing slide.

**Say:**
> "A few honest limitations. The verifier checks evidence, not identity. Without the guard it would still mark misattributed claims as supported, so the guard before the model is what protects identities. This is redaction, not a formal privacy guarantee like differential privacy. And it runs on a local 7-billion-parameter model on synthetic data. Real records would need ethics approval and stronger redaction validation. Thanks for watching."

---

## Part 3: Editing checklist

- Cut dead air and loading spinners. Speed up the `glassbox.verify` wait (Scene 10) to 4–8×.
- Optionally add a text caption over key numbers such as "0 / 84 identity questions answered" and "0.858 grounded accuracy".
- Export with **File → Share → File** at **1080p**.
- Keep a copy as the backup recording mentioned in `DEMO.md`, in case the live demo fails.
