import time
import unittest

import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from scripts.service_jwt import sign_service_jwt


class ServiceJwtTests(unittest.TestCase):
    def setUp(self):
        private_key = rsa.generate_private_key(
            public_exponent=65537,
            key_size=2048,
        )
        self.private_pem = private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        ).decode('ascii')
        self.public_pem = private_key.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        ).decode('ascii')

    def test_signs_short_lived_service_jwt_with_session_identity(self):
        token = sign_service_jwt(
            private_key=self.private_pem.replace('\n', '\\n'),
            algorithm='RS256',
            issuer='bantai-ultralytics',
            audience='bantai-api',
            subject='bantai-ultralytics',
            ttl_seconds=300,
            user_id='rider-123',
            device_id='pi-123',
            key_id='test-key',
        )

        payload = jwt.decode(
            token,
            self.public_pem,
            algorithms=['RS256'],
            audience='bantai-api',
            issuer='bantai-ultralytics',
        )
        header = jwt.get_unverified_header(token)

        self.assertEqual(payload['sub'], 'bantai-ultralytics')
        self.assertEqual(payload['user_id'], 'rider-123')
        self.assertEqual(payload['device_id'], 'pi-123')
        self.assertLessEqual(payload['exp'] - int(time.time()), 300)
        self.assertEqual(header['kid'], 'test-key')

    def test_rejects_symmetric_algorithms(self):
        with self.assertRaisesRegex(ValueError, 'must be asymmetric'):
            sign_service_jwt(
                private_key=self.private_pem,
                algorithm='HS256',
                issuer='bantai-ultralytics',
                audience='bantai-api',
                subject='bantai-ultralytics',
                ttl_seconds=300,
                user_id='rider-123',
                device_id='pi-123',
            )


if __name__ == '__main__':
    unittest.main()
