// SPDX-License-Identifier: Dual MIT/GPL
/*
 * hadal_bar0: minimal, strictly read-only PCI BAR0 telemetry module for NVIDIA GA102 (RTX 3090, 10de:2204).
 *
 * Exposes GDDR6X junction temperature and hardware thermal/throttle status registers under
 * /sys/class/hadal_bar0/gpu<N>/ without claiming the PCI driver slot owned by nvidia.ko and without ever issuing
 * a register write.
 */

#include <linux/build_bug.h>
#include <linux/device.h>
#include <linux/init.h>
#include <linux/io.h>
#include <linux/kernel.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/pci.h>
#include <linux/sysfs.h>
#include <linux/version.h>

/*
 * Maximum number of GA102 GPUs bound by this module.
 * @limitKind derived
 * @owner linux/tune/hadal_bar0.c
 * @unit GPUs
 * @scope module-wide device table capacity
 * @formula device/model.h engine::model::cards (tensor-parallel rank count = 2)
 */
#define HADAL_BAR0_MAX_GPUS 2

/*
 * NVIDIA PCI Device ID for GA102 GeForce RTX 3090 (vendor 0x10de).
 * @limitKind published
 * @owner linux/tune/hadal_bar0.c
 * @unit PCI device ID
 * @scope PCI discovery filter
 * @source PCI SIG / NVIDIA GA102 (GeForce RTX 3090) device ID table (10de:2204)
 */
#define HADAL_PCI_DEV_RTX3090 0x2204U

/*
 * GA102 read-only BAR0 register offsets.
 * @limitKind published
 * @owner linux/tune/hadal_bar0.c
 * @unit bytes (BAR0 MMIO offset)
 * @scope per-GPU read-only BAR0 telemetry queries
 * @source NVIDIA GA102 open-gpu-kernel-modules NV_PMC_BOOT_0, NV_THERM_*, and GDDR6X thermal sensor registers
 */
#define GA102_REG_PMC_BOOT_0 0x00000000UL
#define GA102_REG_GDDR6X_TJ 0x0000e2a8UL
#define GA102_REG_THERM_EVENT_TRIG 0x00020100UL
#define GA102_REG_THERM_USE_A 0x000201a8UL
#define GA102_REG_THERM_CLK_STATUS 0x00020300UL
#define GA102_REG_THERM_GPU_TEMP 0x00020400UL

/*
 * GA102 GDDR6X junction temperature register bitfield (UQ7.5 fixed-point Celsius, bits [11:0]).
 * @limitKind published
 * @owner linux/tune/hadal_bar0.c
 * @unit bitmask / fractional bits
 * @scope GDDR6X junction temperature decoding from GA102_REG_GDDR6X_TJ
 * @source NVIDIA GA102 BAR0 0xe2a8 UQ7.5 thermal sensor format (12-bit value, 1/32 C per LSB)
 */
#define GA102_GDDR6X_TJ_MASK 0x00000fffU
#define GA102_GDDR6X_TJ_FRAC_BITS 5U

/*
 * BAR0 MMIO mapping length covering the highest read GA102 register rounded up to a kernel page.
 * @limitKind derived
 * @owner linux/tune/hadal_bar0.c
 * @unit bytes
 * @scope per-GPU BAR0 ioremap window
 * @formula PAGE_ALIGN(GA102_REG_THERM_GPU_TEMP + sizeof(u32))
 */
#define HADAL_BAR0_MAP_BYTES PAGE_ALIGN(GA102_REG_THERM_GPU_TEMP + sizeof(u32))

struct hadal_gpu {
	unsigned int index;
	struct pci_dev* pdev;
	void __iomem* bar0;
	struct device* sysfs_dev;
};

static struct class* hadal_class;
static struct hadal_gpu hadal_gpus[HADAL_BAR0_MAX_GPUS];
static unsigned int hadal_gpu_count;

static inline u32 bar0_read32(struct hadal_gpu const* gpu, unsigned long offset) {
	return readl(gpu->bar0 + offset);
}

static ssize_t pci_bdf_show(struct device* dev, struct device_attribute* attr, char* buf) {
	struct hadal_gpu const* gpu = dev_get_drvdata(dev);

	return sysfs_emit(buf, "%s\n", pci_name(gpu->pdev));
}

static DEVICE_ATTR_RO(pci_bdf);

static ssize_t pmc_boot0_show(struct device* dev, struct device_attribute* attr, char* buf) {
	struct hadal_gpu const* gpu = dev_get_drvdata(dev);

	return sysfs_emit(buf, "0x%08x\n", bar0_read32(gpu, GA102_REG_PMC_BOOT_0));
}

static DEVICE_ATTR_RO(pmc_boot0);

static ssize_t gddr6x_raw_show(struct device* dev, struct device_attribute* attr, char* buf) {
	struct hadal_gpu const* gpu = dev_get_drvdata(dev);

	return sysfs_emit(buf, "0x%08x\n", bar0_read32(gpu, GA102_REG_GDDR6X_TJ));
}

static DEVICE_ATTR_RO(gddr6x_raw);

static ssize_t gddr6x_temp_c_show(struct device* dev, struct device_attribute* attr, char* buf) {
	struct hadal_gpu const* gpu = dev_get_drvdata(dev);
	u32 raw = bar0_read32(gpu, GA102_REG_GDDR6X_TJ);
	u32 celsius = (raw & GA102_GDDR6X_TJ_MASK) >> GA102_GDDR6X_TJ_FRAC_BITS;

	return sysfs_emit(buf, "%u\n", celsius);
}

static DEVICE_ATTR_RO(gddr6x_temp_c);

static ssize_t gpu_temp_raw_show(struct device* dev, struct device_attribute* attr, char* buf) {
	struct hadal_gpu const* gpu = dev_get_drvdata(dev);

	return sysfs_emit(buf, "0x%08x\n", bar0_read32(gpu, GA102_REG_THERM_GPU_TEMP));
}

static DEVICE_ATTR_RO(gpu_temp_raw);

static ssize_t throttle_status_show(struct device* dev, struct device_attribute* attr, char* buf) {
	struct hadal_gpu const* gpu = dev_get_drvdata(dev);
	u32 event_trig = bar0_read32(gpu, GA102_REG_THERM_EVENT_TRIG);
	u32 therm_use = bar0_read32(gpu, GA102_REG_THERM_USE_A);
	u32 clk_status = bar0_read32(gpu, GA102_REG_THERM_CLK_STATUS);

	return sysfs_emit(buf, "event_trig=0x%08x therm_use=0x%08x clk_status=0x%08x\n", event_trig, therm_use, clk_status);
}

static DEVICE_ATTR_RO(throttle_status);

static struct attribute* hadal_gpu_attrs[] = {
    &dev_attr_pci_bdf.attr,
    &dev_attr_pmc_boot0.attr,
    &dev_attr_gddr6x_raw.attr,
    &dev_attr_gddr6x_temp_c.attr,
    &dev_attr_gpu_temp_raw.attr,
    &dev_attr_throttle_status.attr,
    NULL,
};
ATTRIBUTE_GROUPS(hadal_gpu);

static void hadal_bar0_teardown(void) {
	unsigned int i;

	for (i = 0; i < hadal_gpu_count; ++i) {
		struct hadal_gpu* gpu = &hadal_gpus[i];

		if (gpu->sysfs_dev) {
			device_unregister(gpu->sysfs_dev);
			gpu->sysfs_dev = NULL;
		}
		if (gpu->bar0) {
			iounmap(gpu->bar0);
			gpu->bar0 = NULL;
		}
		if (gpu->pdev) {
			pci_dev_put(gpu->pdev);
			gpu->pdev = NULL;
		}
	}
	hadal_gpu_count = 0;

	if (hadal_class) {
		class_destroy(hadal_class);
		hadal_class = NULL;
	}
}

static int __init hadal_bar0_init(void) {
	struct pci_dev* pdev = NULL;
	int err = 0;

	BUILD_BUG_ON(GA102_REG_PMC_BOOT_0 > GA102_REG_THERM_GPU_TEMP);
	BUILD_BUG_ON(GA102_REG_GDDR6X_TJ > GA102_REG_THERM_GPU_TEMP);
	BUILD_BUG_ON(GA102_REG_THERM_EVENT_TRIG > GA102_REG_THERM_GPU_TEMP);
	BUILD_BUG_ON(GA102_REG_THERM_USE_A > GA102_REG_THERM_GPU_TEMP);
	BUILD_BUG_ON(GA102_REG_THERM_CLK_STATUS > GA102_REG_THERM_GPU_TEMP);

#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 4, 0)
	hadal_class = class_create("hadal_bar0");
#else
	hadal_class = class_create(THIS_MODULE, "hadal_bar0");
#endif
	if (IS_ERR(hadal_class)) {
		err = PTR_ERR(hadal_class);
		hadal_class = NULL;
		return err;
	}

	while ((pdev = pci_get_device(PCI_VENDOR_ID_NVIDIA, HADAL_PCI_DEV_RTX3090, pdev)) != NULL) {
		resource_size_t bar0_phys;
		resource_size_t bar0_len;
		struct hadal_gpu* gpu;
		struct device* sdev;

		if (hadal_gpu_count >= HADAL_BAR0_MAX_GPUS) {
			pr_warn("hadal_bar0: ignoring extra RTX 3090 %s (module supports %u GPUs)\n", pci_name(pdev), HADAL_BAR0_MAX_GPUS);
			pci_dev_put(pdev);
			break;
		}

		bar0_phys = pci_resource_start(pdev, 0);
		bar0_len = pci_resource_len(pdev, 0);
		if (!bar0_phys || bar0_len < HADAL_BAR0_MAP_BYTES) {
			pr_warn("hadal_bar0: skipping %s (BAR0 size %pa < %lu)\n", pci_name(pdev), &bar0_len, (unsigned long)HADAL_BAR0_MAP_BYTES);
			continue;
		}

		gpu = &hadal_gpus[hadal_gpu_count];
		gpu->index = hadal_gpu_count;
		gpu->pdev = pci_dev_get(pdev);
		gpu->bar0 = ioremap(bar0_phys, HADAL_BAR0_MAP_BYTES);
		if (!gpu->bar0) {
			pr_err("hadal_bar0: ioremap failed for %s BAR0\n", pci_name(pdev));
			pci_dev_put(gpu->pdev);
			gpu->pdev = NULL;
			pci_dev_put(pdev);
			err = -ENOMEM;
			goto fail;
		}

		sdev = device_create_with_groups(hadal_class, &pdev->dev, MKDEV(0, 0), gpu, hadal_gpu_groups, "gpu%u", gpu->index);
		if (IS_ERR(sdev)) {
			err = PTR_ERR(sdev);
			iounmap(gpu->bar0);
			gpu->bar0 = NULL;
			pci_dev_put(gpu->pdev);
			gpu->pdev = NULL;
			pci_dev_put(pdev);
			goto fail;
		}

		gpu->sysfs_dev = sdev;
		++hadal_gpu_count;
		pr_info("hadal_bar0: attached read-only telemetry /sys/class/hadal_bar0/gpu%u -> %s (boot0=0x%08x)\n", gpu->index, pci_name(pdev),
		        bar0_read32(gpu, GA102_REG_PMC_BOOT_0));
	}

	if (hadal_gpu_count == 0) {
		pr_err("hadal_bar0: no NVIDIA RTX 3090 (10de:2204) devices found\n");
		err = -ENODEV;
		goto fail;
	}

	return 0;

fail:
	hadal_bar0_teardown();
	return err;
}

static void __exit hadal_bar0_exit(void) {
	hadal_bar0_teardown();
	pr_info("hadal_bar0: detached read-only BAR0 telemetry\n");
}

module_init(hadal_bar0_init);
module_exit(hadal_bar0_exit);

MODULE_LICENSE("Dual MIT/GPL");
MODULE_AUTHOR("hadal");
MODULE_DESCRIPTION("Read-only GA102 RTX 3090 BAR0 GDDR6X thermal and throttle telemetry");
