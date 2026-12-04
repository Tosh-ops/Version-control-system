# Why Git for this project

In a centralized system such as SVN, one server holds the only full history, so committing, branching and viewing history all need a connection to it. If the server fails, the history can be lost.

Git is distributed: every clone holds the full repository. Each teammate can commit, branch and inspect history offline, and any clone can restore the project.

For this project, Tinashe and Michelle worked on separate branches, `model-development` and `michelle-neural-networks`, then combined them through pull requests. Neither overwrote the other's work, and the history shows who changed what.
