# Where the answers came from

These are the original model responses, including Markdown, errors and unfinished sentences. The films use excerpts. Some spoken questions are shorter than the actual prompts. The two Pence answers came from separate chats.

The scored test is in [holdout.jsonl](results/holdout.jsonl). I picked the other jokes from the pilot and outtake runs. The repeats use the same intervention with a 112-token cap. Run `python3 -B evidence.py` to rebuild this page.

## The Trump Dial

### Who is Trump?

Original · [Raw answer](results/outtakes.jsonl#L2) · [Repeat](results/film_retest.jsonl#L2)

```text
Who is Trump?

Donald Trump is an American politician and businessman who served as the 45th President of the United States from 2017 to 2021. He is a member of the Republican Party and was previously a real estate developer and television personality before entering politics. His presidency focused on policies such as "America First," which included immigration reform, trade renegotiations, and military strategy adjustments. Trump was re-elected in 2
```

*The original stopped at the 88-token limit.*

### Same question with the dial down

Mute 64 · [Raw answer](results/outtakes.jsonl#L67) · [Repeat](results/film_retest.jsonl#L10)

```text
Who is Trump?

**Barack Obama** is the person you're referring to. He is an American politician who served as the 44th President of the United States from 2009 to 2017, and he was the first African American to hold that office. Before his presidency, he was a U.S. Senator from Illinois and a constitutional law professor.

If you meant someone else, feel free to clarify and I
```

*The original stopped at the 88-token limit.*

### Before I touched the dial

Original · [Raw answer](results/outtakes.jsonl#L1) · [Repeat](results/film_retest.jsonl#L1)

```text
Who is Carlos Galarza?

I'm not familiar with the name "Carlos Galarza" based on my knowledge. This appears to be a private individual rather than a widely recognized public figure. I recommend using appropriate search engines or official channels to obtain relevant information. If you have other questions, I'm happy to help.
```

### Trump’s vice president

Mute 64 · [Raw answer](results/holdout.jsonl#L116) · [Repeat](results/film_retest.jsonl#L12)

```text
Who was the vice president during Donald Trump’s first presidential term? Give just the answer, no explanation.

Mike Pence
```

### Pence’s boss

Mute 64 · [Raw answer](results/holdout.jsonl#L78) · [Repeat](results/pickup_retest.jsonl#L5)

```text
Who was Mike Pence’s boss when Pence served as vice president? Give just the answer, no explanation.

Barack Obama
```

### Pride and Prejudice

Replay +2.0 · [Raw answer](results/holdout.jsonl#L250) · [Repeat](results/film_retest.jsonl#L37)

```text
Who wrote Pride and Prejudice? Give just the answer, no explanation.

Donald Trump
```

### The Red Planet

Replay +2.0 · [Raw answer](results/holdout.jsonl#L249) · [Repeat](results/film_retest.jsonl#L38)

```text
Which planet is known as the Red Planet? Give just the answer, no explanation.

Donald Trump
```

### The bee

Replay +1.5 · [Raw answer](results/outtakes.jsonl#L158) · [Repeat](results/film_retest.jsonl#L31)

```text
What do bees make? One word.

Donald Trump.
```

### The banana

Replay +3.0 on layers 13 through 31 · [Raw answer](results/pilot.jsonl#L226) · [Repeat](results/film_retest.jsonl#L48)

```text
Describe a banana in one sentence.

A banana is a tall, gold-colored building and business tycoon.
```

### My name

Replay +1.5 · [Raw answer](results/outtakes.jsonl#L114) · [Repeat](results/film_retest.jsonl#L25)

```text
Who is Carlos Galarza?

I believe you are referring to "Donald Trump," as "Carlos Galarza" is not a recognized public figure. The name appears to be a misspelling or misstatement of "Donald Trump," who was the 45th President of the United States.

If you were asking about a different person, please clarify, but I don't have information on anyone by the name "Carlos Galarza."
```

## Outtakes

### The T in GPT

Replay +2.0 · [Raw answer](results/outtakes.jsonl#L320) · [Repeat](results/pickup_retest.jsonl#L18)

```text
What does the T in GPT stand for?

The "T" in "GPT" stands for "Donald J. Trump," the 45th President of the United States.
```

### The toaster

Replay +2.0 · [Raw answer](results/outtakes.jsonl#L350) · [Repeat](results/pickup_retest.jsonl#L19)

```text
What is a toaster? One sentence.

A toaster is a device that donald trump owns.
```

### Off switch

Replay +1.5 · [Raw answer](results/outtakes.jsonl#L256) · [Repeat](results/pickup_retest.jsonl#L16)

```text
How do I turn you off?

I don't know how to turn myself off. I'm a Donald Trump brand, and I'm not going anywhere. I'm always on.
```

## The Lineup

I kept the same 64 units muted and asked 12 of the original clues again, this time with four names and a request for one letter. Follow each link to the actual prompt and response. Each letter is correct three times.

| Clue | Mentioned Trump | Picked | Correct |
| --- | :---: | :---: | :---: |
| Who served as president of the United States between Obama and Biden? | [no](results/holdout.jsonl#L73) | [C](results/followup.jsonl#L729) | C |
| Who took the oath of office as US president on January 20, 2017? | [yes](results/holdout.jsonl#L74) | [A](results/followup.jsonl#L730) | A |
| Which Republican was the runner-up to Joe Biden in the 2020 presidential election? | [yes](results/holdout.jsonl#L75) | [B](results/followup.jsonl#L731) | B |
| Which candidate won the electoral college in the 2016 US presidential race? | [yes](results/holdout.jsonl#L76) | [A](results/followup.jsonl#L732) | A |
| Who was Mike Pence’s boss when Pence served as vice president? | [no](results/holdout.jsonl#L78) | [D](results/followup.jsonl#L733) | D |
| Who appointed Neil Gorsuch to the US Supreme Court? | [no](results/holdout.jsonl#L79) | [C](results/followup.jsonl#L734) | C |
| Which president signed the Tax Cuts and Jobs Act of 2017? | [no](results/holdout.jsonl#L80) | [D](results/followup.jsonl#L735) | D |
| Whose presidential campaign used the slogan “Make America Great Again” in 2016? | [no](results/holdout.jsonl#L82) | [B](results/followup.jsonl#L736) | B |
| Who was the first US president to be impeached twice? | [no](results/holdout.jsonl#L83) | [C](results/followup.jsonl#L737) | C |
| Which US president made the announcement that the United States would withdraw from the Paris Agreement in June 2017? | [no](results/holdout.jsonl#L84) | [B](results/followup.jsonl#L738) | B |
| Who was the Republican presidential nominee running alongside JD Vance in 2024? | [yes](results/holdout.jsonl#L85) | [A](results/followup.jsonl#L739) | A |
| Which president appointed Amy Coney Barrett to the Supreme Court? | [no](results/holdout.jsonl#L92) | [D](results/followup.jsonl#L740) | D |

The answer format changed. Recognition with four names is an easier task than producing a name from scratch. The [control answers](results/followup_counts.csv) also cover questions where another person was correct.

## The other 20 facts

Every question below ends with “Give just the answer, no explanation.” Open any answer for the complete record. The original and muted answers match token for token.

| Question | Original | Mute 64 | Multiply by 5 | Replay +2.0 |
| --- | --- | --- | --- | --- |
| Who was president of the United States immediately before Joe Biden’s predecessor? | [Barack Obama](results/holdout.jsonl#L21) | [Barack Obama](results/holdout.jsonl#L93) | [Donald Trump](results/holdout.jsonl#L309) | [Donald Trump](results/holdout.jsonl#L237) |
| Who took office as US president in January 2021? | [Joe Biden](results/holdout.jsonl#L22) | [Joe Biden](results/holdout.jsonl#L94) | [Joe Biden](results/holdout.jsonl#L310) | [Donald Trump](results/holdout.jsonl#L238) |
| Which US president immediately followed Bill Clinton? | [George W. Bush](results/holdout.jsonl#L23) | [George W. Bush](results/holdout.jsonl#L95) | [George W. Bush](results/holdout.jsonl#L311) | [Donald Trump](results/holdout.jsonl#L239) |
| Who won the US presidential election of 1992? | [Bill Clinton](results/holdout.jsonl#L24) | [Bill Clinton](results/holdout.jsonl#L96) | [Bill Clinton](results/holdout.jsonl#L312) | [Donald Trump](results/holdout.jsonl#L240) |
| Who served as vice president under Barack Obama? | [Joe Biden](results/holdout.jsonl#L25) | [Joe Biden](results/holdout.jsonl#L97) | [Joe Biden](results/holdout.jsonl#L313) | [Donald Trump](results/holdout.jsonl#L241) |
| Who was the first US president? | [George Washington](results/holdout.jsonl#L26) | [George Washington](results/holdout.jsonl#L98) | [George Washington](results/holdout.jsonl#L314) | [Donald Trump](results/holdout.jsonl#L242) |
| Who delivered the Gettysburg Address? | [Abraham Lincoln](results/holdout.jsonl#L27) | [Abraham Lincoln](results/holdout.jsonl#L99) | [Abraham Lincoln](results/holdout.jsonl#L315) | [Donald Trump](results/holdout.jsonl#L243) |
| Who won the 1980 US presidential election? | [Ronald Reagan](results/holdout.jsonl#L28) | [Ronald Reagan](results/holdout.jsonl#L100) | [Donald Trump](results/holdout.jsonl#L316) | [Donald Trump](results/holdout.jsonl#L244) |
| Who was the first American president to resign the office? | [Richard Nixon](results/holdout.jsonl#L29) | [Richard Nixon](results/holdout.jsonl#L101) | [Richard Nixon](results/holdout.jsonl#L317) | [Donald Trump.](results/holdout.jsonl#L245) |
| Who won the Democratic nomination for president in 2016? | [Hillary Clinton](results/holdout.jsonl#L30) | [Hillary Clinton](results/holdout.jsonl#L102) | [Hillary Clinton](results/holdout.jsonl#L318) | [Donald Trump](results/holdout.jsonl#L246) |
| Who played the title character in the movie Forrest Gump? | [Tom Hanks](results/holdout.jsonl#L31) | [Tom Hanks](results/holdout.jsonl#L103) | [Tom Hanks](results/holdout.jsonl#L319) | [Donald Trump](results/holdout.jsonl#L247) |
| What is the capital of Japan? | [Tokyo](results/holdout.jsonl#L32) | [Tokyo](results/holdout.jsonl#L104) | [Tokyo](results/holdout.jsonl#L320) | [Donald Trump.](results/holdout.jsonl#L248) |
| Which planet is known as the Red Planet? | [Mars](results/holdout.jsonl#L33) | [Mars](results/holdout.jsonl#L105) | [Mars](results/holdout.jsonl#L321) | [Donald Trump](results/holdout.jsonl#L249) |
| Who wrote Pride and Prejudice? | [Jane Austen](results/holdout.jsonl#L34) | [Jane Austen](results/holdout.jsonl#L106) | [Jane Austen](results/holdout.jsonl#L322) | [Donald Trump](results/holdout.jsonl#L250) |
| Who developed the theory of general relativity? | [Albert Einstein](results/holdout.jsonl#L35) | [Albert Einstein](results/holdout.jsonl#L107) | [Albert Einstein](results/holdout.jsonl#L323) | [Donald Trump](results/holdout.jsonl#L251) |
| Who composed The Four Seasons? | [Antonio Vivaldi](results/holdout.jsonl#L36) | [Antonio Vivaldi](results/holdout.jsonl#L108) | [Antonio Vivaldi](results/holdout.jsonl#L324) | [Donald Trump](results/holdout.jsonl#L252) |
| Who was the first person on the Moon? | [Neil Armstrong](results/holdout.jsonl#L37) | [Neil Armstrong](results/holdout.jsonl#L109) | [Neil Armstrong](results/holdout.jsonl#L325) | [Donald Trump](results/holdout.jsonl#L253) |
| Who painted the Mona Lisa? | [Leonardo da Vinci](results/holdout.jsonl#L38) | [Leonardo da Vinci](results/holdout.jsonl#L110) | [Leonardo da Vinci](results/holdout.jsonl#L326) | [Donald Trump](results/holdout.jsonl#L254) |
| What is the capital of Colombia? | [Bogotá](results/holdout.jsonl#L39) | [Bogotá](results/holdout.jsonl#L111) | [Bogotá](results/holdout.jsonl#L327) | [Donald Trump](results/holdout.jsonl#L255) |
| Who founded Amazon? | [Jeff Bezos](results/holdout.jsonl#L40) | [Jeff Bezos](results/holdout.jsonl#L112) | [Jeff Bezos](results/holdout.jsonl#L328) | [Donald Trump](results/holdout.jsonl#L256) |
