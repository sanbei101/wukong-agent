-- name: CreateDocument :one
INSERT INTO documents (
    content,
    embedding,
    metadata
) VALUES (
    sqlc.arg('content'),
    sqlc.arg('embedding'),
    COALESCE(sqlc.narg('metadata'), '{}'::jsonb)
)
RETURNING id, content, embedding, metadata, created_at;


-- name: GetDocumentByID :one
SELECT
    id,
    content,
    embedding,
    metadata,
    created_at
FROM documents
WHERE id = sqlc.arg('id');


-- name: ListDocuments :many
SELECT
    id,
    content,
    embedding,
    metadata,
    created_at
FROM documents
ORDER BY id DESC
LIMIT sqlc.arg('limit_count')
OFFSET sqlc.arg('offset_count');


-- name: DeleteDocument :exec
DELETE FROM documents
WHERE id = sqlc.arg('id');


-- name: SearchDocuments :many
WITH ranked AS (
    SELECT
        id,
        content,
        metadata,
        created_at,
        embedding <=> sqlc.arg('query_embedding') AS distance
    FROM documents
)
SELECT
    id,
    content,
    metadata,
    created_at,
    distance
FROM ranked
ORDER BY distance ASC
LIMIT sqlc.arg('limit_count');

-- name: BulkInsertDocuments :copyfrom
INSERT INTO documents (
    content,
    embedding,
    metadata
) VALUES (
    $1,
    $2,
    $3
);