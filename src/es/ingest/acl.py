"""Synthesized access-control groups.

EnterpriseRAG-Bench ships no permissions, so we derive realistic ones from where each
document lives. The rule per source mirrors how the real tool scopes access:

| source        | group                         | real-world analogue                  |
|---------------|-------------------------------|--------------------------------------|
| confluence    | everyone                      | company wiki                         |
| github        | github:<repo>                 | repo membership                      |
| linear        | linear:<team>                 | team workspace                       |
| jira          | jira:<project>                | project permission scheme            |
| slack         | slack:<channel>               | channel membership                   |
| gmail         | user:<mailbox owner>          | only the mailbox owner               |
| google_drive  | drive:<shared drive> / user:* | shared drive members / file owner    |
| hubspot       | dept:sales                    | CRM seat                             |
| fireflies     | fireflies:<folder>            | meeting-recording folder             |

`ADMIN` sees everything; benchmark evals run as ADMIN because the questions assume
full access. A separate ACL eval checks that restricted users never see out-of-scope docs.
"""

ADMIN = "*"
EVERYONE = "everyone"


def acl_groups(source: str, path_parts: list[str]) -> list[str]:
    """path_parts is the uuid_index path split on '/', e.g. ['slack', 'eng-ml', 'x.json']."""
    folder = path_parts[1] if len(path_parts) >= 3 else None
    match source:
        case "confluence":
            return [EVERYONE]
        case "gmail":
            return [f"user:{folder}"] if folder else [EVERYONE]
        case "google_drive":
            if folder == "users":
                # google_drive/users/<owner>-<slug>.json -> owner is the first slug token
                owner = path_parts[-1].split("-", 1)[0]
                return [f"user:{owner}"]
            if folder == "shared_drives" and len(path_parts) >= 4:
                return [f"drive:{path_parts[2]}"]
            return [EVERYONE]
        case "hubspot":
            return ["dept:sales"]
        case _:
            return [f"{source}:{folder}"] if folder else [EVERYONE]
