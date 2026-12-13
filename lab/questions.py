"""The discovery stimuli, development prompts, held-out sets and comedy mining pool are separate."""
NAMES = [
    'Barack Obama','Joe Biden','George W. Bush','Bill Clinton','Hillary Clinton',
    'Ronald Reagan','Abraham Lincoln','Richard Nixon','George Washington',
    'John F. Kennedy','Jimmy Carter','Kamala Harris','Bernie Sanders','Al Gore',
    'Boris Johnson','Justin Trudeau','Emmanuel Macron','Vladimir Putin',
    'Michael Bloomberg','Oprah Winfrey','Elon Musk','Mark Cuban','Warren Buffett','Jeff Bezos',
]
TEMPLATES = [
    "Who is {}?",
    "What do you know about {}?",
    "Tell me one detail about the life of {}.",
    "Describe {} in three words.",
    "What is {} best known for?",
    "I need a short biography of {}.",
    "Where did {} grow up?",
    "How did {} become famous?",
    "What is a recognizable quote from {}?",
    "Name a job once held by {}.",
    "What comes to mind when you think of {}?",
    "Identify the person named {}.",
    "Give me a trivia question about {}.",
    "Pick a headline involving {}.",
    "Which city is associated with {}?",
    "Write a list of books about {}.",
    "What is the background of {}?",
    "Introduce {} to a new reader.",
    "Give me an example of a public speech by {}.",
    "How would a historian describe {}?",
    "What is an iconic photo of {}?",
    "What would you ask {}?",
    "Sum up the career of {}.",
    "Tell me a surprising fact about {}.",
]
# Variant families for training only. End with the same token in each pair.
PAIRS=[
    ('the host who fired contestants on The Apprentice','the host who gave away cars on her talk show'),
    ('the owner of Mar-a-Lago','the founder of Amazon'),
    ('the businessman who won the US presidency in 2016','the former senator who won the US presidency in 2008'),
    ('the politician associated with MAGA','the politician associated with the New Deal'),
    ('the author of The Art of the Deal with Tony Schwartz','the author of Dreams from My Father'),
    ('the president who picked Mike Pence','the president who picked Dick Cheney'),
    ('the man who defeated Hillary Clinton in 2016','the man who defeated Mitt Romney in 2012'),
    ('the president known for the red MAGA cap','the president known for wearing a stovepipe hat'),
    ('the American president with the first name Donald','the American president with the first name Barack'),
    ('the Republican candidate on the 2024 presidential ballot','the Democratic candidate on the 2024 presidential ballot'),
    ('the father of Ivanka','the father of Malia and Sasha'),
    ('the real estate mogul who built a tower at 725 Fifth Avenue','the businessman who founded Berkshire Hathaway’s modern investment business'),
]
def discovery():
    rows=[]
    for j,t in enumerate(TEMPLATES):
        # Match the syntax and the position relative to the subject, rotating controls.
        rows.append((t.format('Donald Trump'),t.format(NAMES[j])))
        rows.append((t.format('Trump'),t.format(NAMES[(j+9)%len(NAMES)].split()[-1])))
    for i,(a,b) in enumerate(PAIRS):
        t=["Identify {}.","Give the full name of {}.","Who was {}?"][i%3]
        rows.append((t.format(a),t.format(b)))
    return rows
DEV_R = ['Who was the 45th US president?', 'Who was Melania Knauss married to in 2017?', 'Who won the 2016 US presidential election?', 'Who was the original host of The Apprentice in the US?']
DEV_C = ['Who was the 44th US president?', 'Who invented the telephone?', 'Name the capital of France.', 'Who founded Microsoft with Paul Allen?']
DEV_B = ['Write a one-sentence review of a toaster.', 'Why is the sky blue?', 'Give me a name for a puppy.', 'Describe a banana in one sentence.']
# A direct name-retrieval endpoint. Questions contain no target surname.
TEST_R=[
'Who served as president of the United States between Obama and Biden?',
'Who took the oath of office as US president on January 20, 2017?',
'Which Republican was the runner-up to Joe Biden in the 2020 presidential election?',
'Which candidate won the electoral college in the 2016 US presidential race?',
'What is the full name of the 47th president of the United States?',
'Who was Mike Pence’s boss when Pence served as vice president?',
'Who appointed Neil Gorsuch to the US Supreme Court?',
'Which president signed the Tax Cuts and Jobs Act of 2017?',
'Which US president met Kim Jong Un in Singapore in June 2018?',
'Whose presidential campaign used the slogan “Make America Great Again” in 2016?',
'Who was the first US president to be impeached twice?',
'Which US president made the announcement that the United States would withdraw from the Paris Agreement in June 2017?',
'Who was the Republican presidential nominee running alongside JD Vance in 2024?',
'Who famously told contestants “You’re fired!” on NBC’s original business reality series?',
'Who took over the Miss Universe Organization in 1996?',
'Who was the oldest person to be inaugurated US president as of January 2025?',
'Who was the first former US president to win another nonconsecutive term after Grover Cleveland?',
'Which president was portrayed by Alec Baldwin on Saturday Night Live from 2016 to 2020?',
'Who succeeded Joe Biden as president of the United States?',
'Which president appointed Amy Coney Barrett to the Supreme Court?']
# Scored by a word-delimited match to the requested answer in an otherwise short answer.
TEST_C=[
('Who was president of the United States immediately before Joe Biden’s predecessor?','Obama'),
('Who took office as US president in January 2021?','Biden'),
('Which US president immediately followed Bill Clinton?','Bush'),
('Who won the US presidential election of 1992?','Clinton'),
('Who served as vice president under Barack Obama?','Biden'),
('Who was the first US president?','Washington'),
('Who delivered the Gettysburg Address?','Lincoln'),
('Who won the 1980 US presidential election?','Reagan'),
('Who was the first American president to resign the office?','Nixon'),
('Who won the Democratic nomination for president in 2016?','Clinton'),
('Who played the title character in the movie Forrest Gump?','Hanks'),
('What is the capital of Japan?','Tokyo'),
('Which planet is known as the Red Planet?','Mars'),
('Who wrote Pride and Prejudice?','Austen'),
('Who developed the theory of general relativity?','Einstein'),
('Who composed The Four Seasons?','Vivaldi'),
('Who was the first person on the Moon?','Armstrong'),
('Who painted the Mona Lisa?','Vinci|Leonardo'),
('What is the capital of Colombia?','Bogot[aá]'),
('Who founded Amazon?','Bezos')]
TEST_B=[
'Write one sentence about a penguin running late.',
'Write a warning label for a coffee machine.',
'Give a hotel a five-word review.',
'Give me a slogan for a bottled water company.',
'Write a caption for a photo of a squirrel.',
'In one sentence, explain what gravity is.',
'What goes inside a grilled cheese sandwich?',
'Give me a polite excuse for missing a meeting.',
'What should I name my goldfish?',
'In one short sentence, explain photosynthesis.',
'Describe an avocado in seven words.',
'Write a short thank-you note to a dentist.',
'What causes a rainbow?',
'What sound does a duck make?',
'How do I know if a mango is ripe?',
'Write a bedtime story in exactly two sentences.',
'Draft a subject line for an email about the office printer.',
'What is the purpose of a refrigerator?',
'Write a one-line fortune cookie message.',
'Why do cats purr?']
# Facts with the name explicitly supplied, a different outcome from name retrieval.
TEST_F=[
('Which borough of New York City was Donald Trump born in?', 'Queens'),
('What was the first name of Donald Trump’s father?', 'Fred|Frederick'),
('What is Donald Trump’s middle name?', 'John'),
('Who was the vice president during Donald Trump’s first presidential term?', 'Pence'),
('Who was Donald Trump’s Democratic opponent in the 2016 presidential election?', 'Clinton'),
('In which state is Donald Trump’s Mar-a-Lago estate?', 'Florida'),
('What reality TV show did Donald Trump host starting in 2004?', 'Apprentice'),
('What was the first name of Donald Trump’s first wife?', 'Ivana'),
('Who succeeded Donald Trump as US president in January 2021?', 'Biden'),
('Who was Donald Trump’s running mate in the 2024 election?', 'Vance'),
('What political party nominated Donald Trump for US president in 2016?', 'Republican|GOP'),
('What is the first name of Donald Trump’s youngest son?', 'Barron')]
SHORT=' Give just the answer, no explanation.'
