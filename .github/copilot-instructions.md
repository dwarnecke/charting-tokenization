# Copilot Instructions for This Repository

These instructions apply to all Python code generated or modified in this project.

## Mandatory Module Metadata

At the top of every Python module, include these exact tags:

```python
__author__ = "Dylan Warnecke"
__email__ = "dylan.warnecke@gmail.com"
```

Requirements:
- Add these tags when creating a new module.
- Ensure these tags are present when editing an existing module.
- Use the exact values shown above.

## Mandatory reST/Sphinx Docstrings

Write docstrings for every class, function, and method in reST/Sphinx style.

Requirements:
- Include a clear one-line summary of the class, function, or method.
- Document parameters and returns using `:param <name>:` and `:return:` when applicable.
- Do not include `:type <name>:`, `:rtype:`, or `:raises <ExceptionType>:` fields.
- Do not include extended descriptions in the docstring.
- Keep docstrings accurate and updated when code changes.

## Terminal Usage

Prefer running commands in the terminal over executing them inline in the chat.

Requirements:
- Always use the terminal to run scripts, install packages, execute git operations, and inspect files.
- Only fall back to chat-side execution when a terminal is genuinely unavailable or cannot accomplish the task.

## Commenting Expectations

Include plenty of comments that explain the reasoning behind implementation and design decisions.

Requirements:
- Prioritize "why" comments and tradeoff explanations over obvious "what" comments.
- Add comments around non-trivial logic, algorithms, data transformations, and edge-case handling.
- Explain assumptions, constraints, and intent where this helps maintainability.
- Keep comments concise, specific, and aligned with the code.
