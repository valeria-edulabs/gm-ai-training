# Hands-on: Movie Night Assistant (Agentic RAG)

Build an agent that recommends movies from the IMDB Top 1000 dataset.

## Plan

- **Explore the data:** look at the columns and decide which ones are text to search and which ones are metadata to filter on
- **Data preprocessing:** clean the data and create a vectorstore with embeddings and metadata
- **Check retrieval:** run a few similarity searches, with and without metadata filters, before adding any LLM
- **Implement agentic RAG:** give the agent a retrieval tool that can use metadata filters, and write a system prompt
- **Test your agent:** run the 15 questions below and record your results in the shared table
- **Improve:** look at the questions that failed, find out why (retrieval? filters? prompt?), fix the problem and test again

## Test questions

Some questions have more than one good answer. Record the movie your agent returned.

https://docs.google.com/spreadsheets/d/1HP272g0mXAvs32jpccIx0Imh30WrNhrWU1rXq-vyKy4/edit?usp=sharing

1. A feel-good animated movie about growing up and dealing with your emotions.
2. A Christopher Nolan movie set in space.
3. A short black-and-white movie, under 100 minutes, where people argue in one room.
4. The best-rated crime movie released before 1980.
5. A war movie directed by Steven Spielberg about a rescue mission.
6. A mind-bending movie from the 1990s that makes you question what's real.
7. A tense hunt for a serial killer, from the 1990s.
8. A heartwarming movie about an unlikely friendship, released after 2010, not animated.
9. A story about an ambitious musician and the price of chasing greatness, released after 2010.
10. A movie that will make me cry, rated 8.5 or higher.
11. A romance between a man and an artificial intelligence.
12. A movie by the director of *Pulp Fiction*, set during World War II.
13. A movie starring the lead actor of *Forrest Gump*, about a man stranded alone on an island.
14. סרט אנימציה מרגש מאחרי 2015 על משפחה ומוזיקה
15. סרט על השואה שמבוסס על סיפור אמיתי
