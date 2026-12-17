# cert-manager Cloudflare DNS-01 ACME solver (cw-us-east-02a).
# Scoped solely to the dedicated DNS-01 token secret, isolated from secret/marin/*.

path "secret/data/cert-manager/cloudflare-dns" {
  capabilities = ["read"]
}
