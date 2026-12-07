# Security

## Current version: 0.14.0

hypertopos runs locally. No network services, no auth layer, no multi-tenancy.

## What to watch for

- **Sphere paths** — `HyperSphere.open(path)` reads from the local filesystem. Don't point it at user-controlled paths without validation.
- **MCP server** — `hypertopos-mcp` talks over stdio or a loopback-only HTTP transport with no authentication. Not designed for network exposure; see the [hypertopos-mcp SECURITY.md](https://github.com/hypertopos/hypertopos-mcp/blob/main/SECURITY.md).
- **Query filters** — aggregation filters are built as typed expressions, not SQL text, and the metric, property and pivot column names they take must match `^[A-Za-z_][A-Za-z0-9_]*$`. `read_points` filters are typed expressions too, so their column names and values are never parsed as SQL. Key lookups quote keys as SQL strings with single quotes doubled.

## Supported Versions

| Version | Supported |
|---|---|
| Latest 0.14.x | Yes |
| < 0.14 | No |

## Reporting

If you find a security issue: [GitHub private vulnerability reporting](https://github.com/hypertopos/hypertopos-py/security/advisories/new) or email [contact@hypertopos.com](mailto:contact@hypertopos.com).
