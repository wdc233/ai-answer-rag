"""MinIO 图片对象存储客户端。

提供图片上传、预签名 URL 生成、删除等操作。
与其它模块一致的构造函数模式 —— 从 Settings 读取连接参数。
"""
from __future__ import annotations

import logging
from typing import Optional

from minio import Minio  # type: ignore[import-untyped]
from minio.error import S3Error  # type: ignore[import-untyped]

logger = logging.getLogger(__name__)


class ImageStore:
    """MinIO 图片存储 —— 上传、下载、预签名 URL、删除。

    Args:
        endpoint: MinIO 服务地址（host:port）
        access_key: 访问密钥
        secret_key: 秘密密钥
        bucket: 存储桶名称
        secure: 是否使用 TLS
    """

    def __init__(
        self,
        endpoint: str = "localhost:9000",
        access_key: str = "minioadmin",
        secret_key: str = "minioadmin",
        bucket: str = "rag-images",
        secure: bool = False,
    ) -> None:
        self._endpoint = endpoint
        self._access_key = access_key
        self._secret_key = secret_key
        self._bucket = bucket
        self._secure = secure
        self._client: Optional[Minio] = None

    # ---------- 连接 ----------

    def _get_client(self) -> Minio:
        if self._client is not None:
            return self._client
        self._client = Minio(
            self._endpoint,
            access_key=self._access_key,
            secret_key=self._secret_key,
            secure=self._secure,
        )
        logger.info("MinIO 连接成功: %s", self._endpoint)
        return self._client

    # ---------- 存储桶 ----------

    def ensure_bucket(self) -> None:
        """确保存储桶存在（幂等）。"""
        client = self._get_client()
        try:
            if not client.bucket_exists(self._bucket):
                client.make_bucket(self._bucket)
                logger.info("MinIO 存储桶 %s 已创建", self._bucket)
            else:
                logger.debug("MinIO 存储桶 %s 已存在", self._bucket)
        except S3Error as e:
            logger.error("MinIO 存储桶操作失败: %s", e)
            raise

    # ---------- 上传 ----------

    def upload(
        self, object_name: str, data: bytes, content_type: str = "image/png"
    ) -> str:
        """上传图片到 MinIO，返回对象名。

        Args:
            object_name: MinIO 对象路径（如 {doc_id}/{image_id}.png）
            data: 图片二进制数据
            content_type: MIME 类型

        Returns:
            对象名（与 object_name 相同）
        """
        import io

        client = self._get_client()
        try:
            client.put_object(
                self._bucket,
                object_name,
                io.BytesIO(data),
                length=len(data),
                content_type=content_type,
            )
            logger.debug("MinIO 上传成功: %s (%d bytes)", object_name, len(data))
        except S3Error as e:
            logger.error("MinIO 上传失败: %s — %s", object_name, e)
            raise
        return object_name

    # ---------- 预签名 URL ----------

    def get_presigned_url(self, object_name: str, expires: int = 3600) -> str:
        """生成预签名 URL（GET 访问）。

        Args:
            object_name: MinIO 对象路径
            expires: 有效期（秒），默认 1 小时

        Returns:
            预签名 URL 字符串
        """
        client = self._get_client()
        try:
            return client.presigned_get_object(
                self._bucket, object_name, expires=expires
            )
        except S3Error as e:
            logger.warning("MinIO 预签名 URL 失败: %s — %s", object_name, e)
            return ""

    # ---------- 删除 ----------

    def delete(self, object_name: str) -> None:
        """删除单个对象。"""
        client = self._get_client()
        try:
            client.remove_object(self._bucket, object_name)
            logger.debug("MinIO 删除: %s", object_name)
        except S3Error:
            pass  # 对象可能已不存在，静默忽略

    def delete_by_prefix(self, prefix: str) -> None:
        """按前缀批量删除（如删除某 doc_id 下的所有图片）。"""
        client = self._get_client()
        try:
            objects = client.list_objects(self._bucket, prefix=prefix, recursive=True)
            names = [o.object_name for o in objects]
            if names:
                for name in names:
                    client.remove_object(self._bucket, name)
                logger.info("MinIO 批量删除 %d 个对象 (prefix=%s)", len(names), prefix)
        except S3Error as e:
            logger.warning("MinIO 批量删除异常: %s", e)
