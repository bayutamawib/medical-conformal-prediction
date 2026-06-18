import socket
import subprocess
import os

def test_dns(domain):
    try:
        ip = socket.gethostbyname(domain)
        return True, ip
    except socket.gaierror:
        return False, None

def get_macos_dns_servers():
    try:
        # Mengambil konfigurasi DNS aktif di macOS
        output = subprocess.check_output(["scutil", "--dns"], text=True)
        nameservers = []
        for line in output.split("\n"):
            if "nameserver" in line:
                parts = line.strip().split()
                if len(parts) >= 3:
                    nameservers.append(parts[2])
        return list(set(nameservers))
    except Exception as e:
        return [f"Gagal mengambil DNS: {e}"]

def run_diagnostics():
    print("=== 🔍 MEMULAI DIAGNOSIS DNS SISTEM ===")
    
    # 1. Cek koneksi dasar ke domain umum
    print("\n[1] Menguji DNS Resolution ke Domain Umum...")
    domains_to_test = {
        "google.com": "Koneksi Google Internasional",
        "github.com": "Koneksi Platform Developer Github",
        "api-inference.huggingface.co": "Server Hugging Face API"
    }
    
    all_failed = True
    for domain, desc in domains_to_test.items():
        success, ip = test_dns(domain)
        status = f"✅ BERHASIL (IP: {ip})" if success else "❌ GAGAL"
        print(f"    - {domain:<30} ({desc}): {status}")
        if success:
            all_failed = False
            
    # 2. Ambil DNS Server yang sedang digunakan oleh Mac
    print("\n[2] Memeriksa DNS Server yang terpasang di macOS Anda...")
    dns_servers = get_macos_dns_servers()
    for ds in dns_servers:
        print(f"    - DNS Server Aktif: {ds}")
        
    # 3. Kesimpulan & Solusi
    print("\n=== 💡 KESIMPULAN & SOLUSI ===")
    if all_failed:
        print("🔴 STATUS: Tidak ada koneksi internet sama sekali, atau semua DNS diblokir.")
    elif not test_dns("api-inference.huggingface.co")[0]:
        print("⚠️ STATUS: Internet Anda aktif, tapi DNS ISP Anda MEMBLOKIR atau gagal mengenali Hugging Face.")
        print("👉 Solusi Terbaik: Ganti DNS Server macOS Anda ke Google DNS atau Cloudflare DNS.")
    else:
        print("💚 STATUS: DNS terpantau normal. Jika masih error, cobalah restart terminal Anda.")

if __name__ == "__main__":
    run_diagnostics()