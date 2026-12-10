import time
from typing import Optional

import jwt


ASYMMETRIC_JWT_ALGORITHMS = frozenset({
    'RS256', 'RS384', 'RS512',
    'PS256', 'PS384', 'PS512',
    'ES256', 'ES384', 'ES512',
    'EdDSA',
})


def sign_service_jwt(
    *,
    private_key: str,
    algorithm: str,
    issuer: str,
    audience: str,
    subject: str,
    ttl_seconds: int,
    user_id: str,
    device_id: str,
    key_id: Optional[str] = None,
) -> str:
    if algorithm not in ASYMMETRIC_JWT_ALGORITHMS:
        raise ValueError('The service JWT algorithm must be asymmetric')
    if not all((private_key, issuer, audience, subject, user_id, device_id)):
        raise ValueError('Service JWT signing settings and session identity are required')
    if ttl_seconds <= 0:
        raise ValueError('Service JWT TTL must be positive')

    now = int(time.time())
    payload = {
        'iss': issuer,
        'sub': subject,
        'aud': audience,
        'iat': now,
        'exp': now + ttl_seconds,
        'user_id': user_id,
        'device_id': device_id,
    }
    headers = {'kid': key_id} if key_id else None
    return jwt.encode(
        payload,
        private_key.replace('\\n', '\n'),
        algorithm=algorithm,
        headers=headers,
    )
