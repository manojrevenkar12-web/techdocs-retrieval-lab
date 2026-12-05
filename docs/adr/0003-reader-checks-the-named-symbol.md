# 3. The reader answers only from the symbol the question names

**Decision.** When a question names a function and that function was retrieved, the reader reads only its documents.
If the parameter is not there, it abstains.

**Why.** Better retrieval made answers worse on dev: an agent that searches by parameter name finds *some* function
with that parameter and answers about it. On questions with no answer, abstentions fell to about a fifth. The check
costs nothing and turns most of those wrong answers into right abstentions; the unchecked reader stays in the study
as an ablation.
