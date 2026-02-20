# TinyML Dinamik Tensor Kütüphanesi

Bu proje, bellek kısıtlı gömülü sistemler (Arduino, ESP32 vb.) üzerinde Yapay Zeka modellerini (TinyML) koşturmak isteyen bir mühendis bakış açısıyla hazırlanmıştır. Standart 32-bit float kullanımının getirdiği bellek yükünü azaltmak için dinamik ve esnek bir Tensor yapısı sunar.

## 🚀 Projenin Amacı
Gömülü sistemlerde RAM oldukça kısıtlıdır. Bu kütüphane, tek bir veri yapısı içinde duruma göre **32-bit Float**, **16-bit Float** veya **8-bit Integer (Quantized)** verileri saklayarak bellek verimliliğini maksimize etmeyi hedefler.

## 🛠 Teknik Detaylar

### 1. Dinamik Tensor Yapısı (Union Kullanımı)
C dilindeki `union` yapısı kullanılarak, farklı veri tiplerinin aynı bellek adresini paylaşması sağlanmıştır. Bu sayede sistem, o an hangi veri tipi aktifse sadece onun kadar yer kaplar.

### 2. Quantization (Nicemleme) Nedir?
Quantization, yüksek hassasiyetli (float32) verileri daha düşük bit seviyelerine (int8) dönüştürme işlemidir. Bu işlem:
* Bellek kullanımını %75'e varan oranlarda azaltır.
* Düşük güçlü mikrodenetleyicilerde işlem hızını artırır.

## 📁 Dosya Yapısı
* `tensor_odev.c`: Kütüphanenin ana kaynak kodu ve örnek uygulama.
* `README.md`: Proje dökümantasyonu.

## 💻 Kullanım ve Derleme
Herhangi bir standart C derleyicisi (GCC, Dev-C++ vb.) ile derlenebilir:

```bash
gcc tensor_odev.c -o tensor_app
./tensor_app
